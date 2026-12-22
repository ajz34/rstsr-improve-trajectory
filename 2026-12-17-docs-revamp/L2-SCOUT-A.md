# L2-SCOUT-A — Fact pack: `eig`, `eigvals` (+ `EigResult`, `EigSide`, `Homogeneous`)

## 0. Scope, repo state, method

- Scout: `phase3-l2-writer/l2-scout-a`; read-only scouting of `/home/a/rstsr_pack/rstsr`. This is the only file written; no edit, format, build, test, or git-mutating operation was performed under the repository.
- Repo: `/home/a/rstsr_pack/rstsr`; branch `261217/docs-revamp`; HEAD `0ae9b9151f43bfe2543644e4a001514a5026fa98`. Snapshot time: 2026-12-18T17:24Z (2026-12-19 01:24 +08:00).
- Evidence convention: every `path:line` is relative to `/home/a/rstsr_pack/rstsr` unless prefixed `~/Git-Others/` (reference checkouts) or `faer-0.24.4/` (crate source). **All repository line numbers are HEAD (`0ae9b915`) unless explicitly marked `worktree`.** The working tree was being edited concurrently during this scout (`rstsr-linalg-traits/src/traits_def.rs` modified; `docs/eig.md`, `docs/eigvals.md`, `tests/doc_draft/eig*.rs` untracked); see §11.3 for the exact snapshot and volatile draft spot-check.
- Reference checkouts and pins: NumPy `v2.5.2` (`48fecee545`) at `~/Git-Others/numpy`; SciPy `dcd143708c` (`v0.17pre-24605-gdcd143708c`) at `~/Git-Others/scipy`; Netlib LAPACK `v3.12.1` (`6ec7f2bc4`) at `~/Git-Others/lapack`; Array API `ff497ed8` (`2023.12-103-gff497ed8`, 2025.12 stub read) at `~/Git-Others/array-api`; CuPy `3988a7ca3` (`v14.3.0-2`) at `~/Git-Others/cupy`; faer `0.24.4` at `~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/faer-0.24.4`.
- Abbreviations used below: `L2/` = `rstsr-linalg-traits/src/`; `BT/` = `rstsr-blas-traits/src/`; `CUDA/` = `crates-device/rstsr-cuda/src/`; `HIP/` = `crates-device/rstsr-hip/src/`; `SHARED/` = `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`; `ENTRY/` = `crates-device/rstsr-cuda/tests/entry_develop/`.
- Method: static reading of source, device/development docs, tracked tests, and reference implementations. No build or runtime execution; every behavior claim is source-derived unless a test is cited as existing coverage. Runtime-unverified items are listed in §11.

### 0.1 Headline facts (highest-value for the writer)

1. **Docs state at HEAD: none of the six generated `eig`/`eigvals` items has any authored doc, and there is no `docs/eig.md` or `docs/eigvals.md`.** All six table rows are `[]`: `L2/traits_def.rs:43,98,149` (`EigAPI`, `eig_f`, `eig`) and `:45,100,151` (`EigvalsAPI`, `eigvals_f`, `eigvals`). The attachment pattern is `#[doc = include_str!("docs/<family>.md")]` on the anchor row (`:150,152` for `eigh`/`eigvalsh`), minimal inline docs on trait and `_f` rows (`:44,99` for `eigh`), empty otherwise (`L2/traits_def.rs:9-24`). Tracking rows are still `todo`/`partial`, batch G3c: `rstsr-linalg-traits/tests/tracking/doc_coverage.csv:29,31,73-75`. `tests/tracking/linalg_differences.md` pins the reference versions (`:9-11`) but has no `eig`/`eigvals` section yet (grep returns only `eigh`/`eigvalsh` entries).
   - **Live worktree (volatile):** by 01:24 local the writer had already created `docs/eig.md` (11.2 KB) and `docs/eigvals.md` (8.3 KB), expanded `EigResult`/`EigSide`/`Homogeneous` docs in the working tree, added `tests/doc_draft/eig.rs` and `eigvals.rs`, and touched other L2 result types in `traits_def.rs`; **the six docs rows were still `[]`** and `tests/doc_draft.rs` did not yet declare the new modules. §11.3 lists factual issues spotted in the current drafts (notably the NumPy/Array API dtype claim, which is wrong).
2. **The device surface is sharply asymmetric; docs must state it explicitly.**
   - `DeviceFaer` implements only the bare standard forms `eig(a)` (right eigenvectors) and `eigvals(a)`, for read-only or owned inputs; no side slot, no `b`, no `Homogeneous`, **no mutable (`TensorMut`) form** — those are compile-time trait errors (`L2/faer_impl/eig.rs:101-123`; `L2/faer_impl/eigvals.rs:51-69`).
   - The six CPU BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceAccelerate`, `DeviceKML`) share one implementation and implement **every form**: `L2/blas_impl/eig.rs:74-543` (16 `EigAPI` impl families) and `L2/blas_impl/eigvals.rs:51-172` (4 `EigvalsAPI` impl families), symlinked into each device as `src/linalg_auto_impl/{eig,eigvals}.rs`.
   - `DeviceCuda` and `DeviceHip` expose the **same Rust form surface as the CPU BLAS devices** (all 16 + 4 forms and all four operand kinds compile), but at run time only the standard problem with `EigSide::Right`/`None` succeeds, with or without `Homogeneous`. Left/both and every generalized `(a, b)` form return `UnImplemented` **before conversion, including for empty inputs** (`CUDA/linalg/func_impl/eig.rs:1-2,16-34`; `CUDA/linalg/ref_impl_blas.rs:195-225`; `CUDA/linalg/func_impl/eigvals.rs:1-2,18-30`).
   - `DeviceCpuSerial` implements none of `EigAPI`/`EigvalsAPI` (no impl in `rstsr-native-impl` or `rstsr-core/src/device_*`; `rg EigAPI` hits only `L2`, the six CPU BLAS crates, and CUDA/HIP-shared source).
3. **`DeviceHip` is not a separate source tree.** `HIP/src/linalg` → `CUDA/src/linalg`, `HIP/src/driver_impl` → `CUDA/src/driver_impl`, `HIP/src/cusolver_wrap` → `CUDA/src/cusolver_wrap`, `HIP/src/backend.rs`/`flags.rs` → CUDA files; `DeviceHip` is a type alias of `DeviceCuda` (`crates-device/rstsr-hip/src/lib.rs:81`; `crates-device/rstsr-hip/src/prelude.rs:71`). The listed HIP symlinks were verified with `ls -ld`. HIP-only observable differences for `eig`: Xgeev resolves as `hipsolverDnXgeev`, requirement string differs, dynamic-linking refuses the route, and **hipSOLVER leaves an in-order mutable `A` intact** (`crates-device/rstsr-hip/support.md:753-770`; `crates-device/rstsr-hip/tests/linalg_func/func_f64/mod.rs:87-105`).
4. **Exact call surface (16 `eig` families / 4 `eigvals` families).** `eig` positional order is `a, b, side, homogeneous`; `eigvals` has no side slot. Full list and operand kinds in §3. On CPU/CUDA/HIP each matrix slot accepts `&TensorAny`, `TensorView`, `Tensor`, or `TensorMut`; generalized `eig` has 4×4 operand combinations. Faer accepts only `&TensorAny`, `TensorView`, `Tensor` (no `TensorMut`). The default side is `Right`; bare `eig(a)`, `eig((a, Homogeneous))`, `eig((a, b))`, `eig((a, b, Homogeneous))` all request right eigenvectors. `eigvals` always runs with `EigSide::None`.
5. **Ownership is asymmetric from the docs' usual simplification.** On CPU BLAS and CUDA/HIP, an in-order **mutable view** (`view_mut`) is used as scratch and overwritten by the driver (cuSOLVER overwrites; hipSOLVER leaves it intact; still contractually destroyed); an **off-order mutable view** is copied into a work buffer and *never written back* — no eig/eigvals walker calls `clone_to_mut`; a read-only view or `&TensorAny` is copied; an **owned `Tensor` is currently copied too** (it enters as a `TensorView` through `to_dyn()`, so `TensorReference::is_ref()` is true), though the public contract is "treat non-read-only inputs as destroyed". All result fields are freshly allocated and never alias an input. `DeviceFaer` only reads its input (zero-copy `MatRef`). Evidence and per-slice details in §7.
6. **Numerical contract.** All result arrays are complex (`Complex<T::Real>`; `f32→c32`, `f64→c64`, `c32→c32`, `c64→c64`), never cast to real. Eigenvalues are unsorted/backend-ordered: CPU `?GEEV`/`?GGEV` order, Faer Schur order, CUDA/HIP vendor `Xgeev` order. CPU standard eigenvectors are LAPACK `?GEEV`'s (unit 2-norm, largest component real); CPU generalized eigenvectors are `?GGEV`'s rescaled by RSTSR to unit 2-norm on both sides (SciPy convention); Faer columns are rescaled to unit 2-norm with no phase convention; CUDA/HIP apply no RSTSR normalization and return vendor `Xgeev` output. Homogeneous spectrum shape is `(..., 2, N)` under RowMajor and `(2, N, ...)` under ColMajor, with alpha on the axis-0 slice and beta on axis 1; standard homogeneous beta is exactly `1+0i`; generalized non-homogeneous divides with SciPy's rules (overflow/underflow-safe; `inf` when `beta=0, alpha≠0`; `NaN` when both vanish, `nan+0j` if every alpha in the slice is real else `nan+nanj`). Details in §6.
7. **CUDA/HIP failure policy.** No host finite check and no host `info` read-back by default. Measured CUDA nonfinite inputs pass through with `info = 0`; no reliable `info > 0` Xgeev case was found. By default a failing slice's output is NaN-filled and the first failure is recorded in the stream poison slot (`poisoned`/`poisoned_f`); with `linalg_check_info=true` the call raises `InvalidValue` naming backend, routine and slice. Poison/raise is tested at kernel/report level, not end-to-end through a failing Xgeev call. Evidence in §8.5.
8. **Stale source claim to avoid repeating.** `L2/blas_impl/eig.rs:17-19` says SciPy casts eigenvectors to a real dtype when a real input has a real spectrum. That is stale for current SciPy (`~/Git-Others/scipy/scipy/linalg/tests/test_decomp.py:205-226`: policy changed in SciPy 2.0.0; `w`/`vl`/`vr` are all complex even for real input/real spectrum). NumPy 2.5.2 *code* also always returns complex (`~/Git-Others/numpy/numpy/linalg/_linalg.py:1500-1510,1256-1265`), even though its docstring is stale (`:1381-1384`); the Array API requires complex (`~/Git-Others/array-api/src/array_api_stubs/_2025_12/linalg.py:221-223,353-354`). The live draft `docs/eig.md:176-180` and `docs/eigvals.md:137-139` repeat this error; see §11.3.
9. **`eigvals` is not an independent algorithm.** On CPU BLAS and CUDA/HIP it calls the same `ref_impl_eig_nd_f` walker with `EigSide::None`, so only the driver job flags differ (`jobvr='N'` vs `'V'`; `jobvl` likewise); no separate rounding contract is documented or tested bitwise. Faer is different at the API level (`eigenvalues()` vs `eigen()`), though both run the same EVD eigenvalues path. Tests compare `eigvals` with `eig` within tolerance except a CUDA rotation equality. Details in §6.6.
10. **Result/type docs to verify or keep in sync.** `EigResult` has no derives and no field docs at HEAD (`L2/traits_def.rs:211-215`); its four conversions and exact panic messages are in §2.2. `EigSide` is `#[non_exhaustive]`, default `Right`, accepts `"none"|"left"|"right"|"both"` with `InvalidValue "invalid eig side '{s}'"` (`:264-332`). `Homogeneous` is a unit struct passed by value (`:334-346`); the HEAD doc says "BLAS devices only", which is inaccurate for CUDA/HIP standard homogeneous (CUDA/HIP implement it; only generalized homogeneous is refused). The writer's working-tree edit already corrects this and the `EigSide` availability wording.

### 0.2 How to use this report

- §1 = docs scaffolding/targets + exports/features; §2 = result/side/marker types; §3 = exact call forms; §4 = shapes/axes/broadcast/empty; §5 = device matrix; §6 = numerical semantics; §7 = ownership; §8 = errors/info; §9 = tests; §10 = reference semantics/differences; §11 = uncertainties + live worktree snapshot and draft spot-check.
- When writing, prefer the **HEAD** anchors for facts; re-anchor `traits_def.rs` lines after the writer's own edits are committed (line numbers there are already shifting).

---

## 1. Surface generation, documentation scaffolding, tracking, exports, features

### 1.1 Generated members and doc attachment

- `L2/lib.rs:4-11` declares `prelude`, `prelude_dev`, `ref_impl_blas`, `stack`, `traits_def`; `faer_impl` is `#[cfg(feature = "faer")]` (`:10-11`). `blas_impl/` is **not** declared by L2's `lib.rs`; those files are shared symlink source for the CPU device crates' `src/linalg_auto_impl/`.
- `L2/traits_def.rs:1-24` documents the pattern: each family is generated three times from one row list — dispatch trait `XAPI`, panic anchor `x` (full docstring, via `docs` column), fallible `x_f` (minimal inline doc). Table 1 (`:34-87`) defines `pub trait LinalgAPI<Inp> { type Out; fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out { Self::func_f(self).rstsr_unwrap() } }`; table 2 (`:89-138`) defines the fallible free functions forwarding to `Args::func_f`; table 3 (`:140-189`) defines the panic anchors forwarding to `Args::func`.
- Doc attachment contract (`L2/traits_def.rs:9-24`): anchor row uses `#[doc = include_str!("docs/<family>.md")]`; trait and `_f` rows carry minimal inline docs (title + `See also`); other rows use `[]`.
- `eig` family rows at HEAD: trait `EigAPI` `:43`, fallible `eig_f` `:98`, anchor `eig` `:149` — all `[]`. `eigvals` family rows: `EigvalsAPI` `:45`, `eigvals_f` `:100`, `eigvals` `:151` — all `[]`.
- Reference rows for `eigh`: `EighAPI` `:44`, `eigh_f` `:99`, anchor `eigh` `:150` (`include_str!("docs/eigh.md")`); `eigvalsh` at `:46,101,152`. So the docs rows to fill for L2 are exactly `:43,98,149` and `:45,100,151`, and the docs files to create are `L2/docs/eig.md` and `L2/docs/eigvals.md`.
- `L2/docs/` at HEAD contains 19 files (`cho_factor.md` … `vector_norm.md`), no `eig.md`/`eigvals.md`; no prior versions exist in git history for those two paths (`git log -- L2/docs/eig.md` empty).

### 1.2 Tracking and differences registry

- `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`:
  - `:29` `family:eig,family,full,todo,G3c,"anchor eig; _f eig_f; trait EigAPI; result EigResult; side EigSide; marker Homogeneous"`
  - `:31` `family:eigvals,family,full,todo,G3c,"anchor eigvals; _f eigvals_f; trait EigvalsAPI; marker Homogeneous"`
  - `:73-75` `type:EigResult`, `type:EigSide`, `type:Homogeneous` all `partial`, batch G3c ("pre-existing type doc; review fields, conversions, panics, order, and family links" etc.).
- `rstsr-linalg-traits/tests/tracking/linalg_differences.md:9-11` pins NumPy v2.5.2, SciPy `dcd1437`, LAPACK `6ec7f2bc4`; its sections currently cover `eigh`/`eigvalsh` and other families, but contain no `eig`/`eigvals` entry (`grep -n "\beig\b\|eigvals"` returns only `eigh`/`eigvalsh` lines). The profile makes the inline docstring differences mandatory and this registry agent-facing; if eig/eigvals differences are recorded there, they would go in this file.
- The task-local policy reference is `.agents/skills/api-doc-conventions/references/linalg-traits.md` (linalg profile): §2 docs attachment, §3 semantic call forms (`O2`, ownership-heavy `O5` when forms differ), §4 result types (fields, conversions, panics), §6 stacked shapes/orders (warning form required when axes/batch/defaults change with order), §7 ownership/scratch, §8 numerical conventions and doc_draft examples, §9 API accordance/differences, §10 tracking.

### 1.3 Exports and feature gates

- `L2/prelude.rs`: traits `EigAPI`, `EigvalsAPI` in `rstsr_traits` (`:2-7`); functions `eig, eig_f, eigvals, eigvals_f` in `rstsr_funcs` (`:11-17`); structs `EigResult, EigSide, Homogeneous` in `rstsr_structs` (`:25-29`).
- Facade: `rstsr/src/prelude.rs:3-5` (linalg traits), `:36-38` (linalg structs), `:132-134` (linalg funcs); `:172-180` re-exports the linalg prelude; `:239-240` exposes `rt::linalg`. All are gated on the facade `linalg` feature.
- Facade features (`rstsr/Cargo.toml`): default `["std","backtrace","rstsr-core/default","faer","faer_as_default","rstsr-openblas?/openmp","rstsr-cuda?/cuda-version-from-build-system"]` (`:39`); `faer` forwards `rstsr-linalg-traits?/faer` (`:45`); `linalg` (`:97-105`) is **not** in default and forwards `rstsr-openblas?/linalg`, `rstsr-mkl?/linalg`, `rstsr-blis?/linalg`, `rstsr-aocl?/linalg`, `rstsr-kml?/linalg`, `rstsr-accelerate?/linalg`. CPU device features `openblas`, `mkl`, `blis`, `aocl`, `kml`, `accelerate` are optional (`:54-59`); CUDA/HIP optional (`:64-66`). So a facade user needs `linalg` **plus** a device feature (except CUDA/HIP need `linalg` + `cuda`/`hip`; Faer is default once `linalg` is enabled).
- L2 crate: `rstsr-linalg-traits/Cargo.toml:28-29` defines `faer = ["rstsr-core/faer", "dep:faer", "dep:faer-ext"]`; dev-dependency `rstsr` is built with `["linalg","faer","openblas"]` (`:24`). `faer_impl/` compiles only with `--features faer`.
- CPU device crates: each has `[features] default = ["linalg"]` (OpenBLAS also `"openmp"`; `crates-device/rstsr-openblas/Cargo.toml:33-38`; `mkl`/`blis`/`aocl`/`accelerate`/`kml` `:30-35`), and `#[cfg(feature = "linalg")] pub mod linalg_auto_impl;` (`crates-device/rstsr-openblas/src/lib.rs:14-15`, same in MKL etc.). `linalg = ["dep:rstsr-linalg-traits"]`.
- CUDA/HIP: `rstsr-linalg-traits` is an unconditional dependency (`crates-device/rstsr-cuda/Cargo.toml:18`; `...rstsr-hip/Cargo.toml:19`) and `pub mod linalg` is unconditional (`crates-device/rstsr-cuda/src/lib.rs:955`; `crates-device/rstsr-hip/src/lib.rs:56`).
- Default CPU alias: `DeviceCpu = DeviceFaer` when `faer_as_default` (default), else `DeviceCpuSerial` (`rstsr-core/src/lib.rs:45-49`). Default `DeviceCpu` therefore has no `eig` impl on a `--no-default-features` build without `faer`; with default facade features + `linalg`, `DeviceCpu::eig` resolves to Faer's bare form.
- Crate-level baseline for other docs: `rstsr-linalg-traits/src/lib.rs:1-11` and `L2/traits_def.rs:1-24` already satisfy the module floor; no change needed there for eig.

### 1.4 Doc-draft wiring (for the doctest requirement)

- Integration test file `rstsr-linalg-traits/tests/doc_draft.rs` declares one module per family with `#[path = "doc_draft/<family>.rs"]` (`:1-40` at HEAD; e.g. `eigh` at `:11-12`, `eigvalsh` at `:14-15`). No `eig`/`eigvals` modules at HEAD; the writer's worktree files `doc_draft/eig.rs`/`eigvals.rs` exist but are not yet declared at the snapshot.
- Existing `L2/tests/doc_draft` file names at HEAD: `cho_factor.rs`, `cho_solve.rs`, `cholesky.rs`, `det.rs`, `eigh.rs`, `eigvalsh.rs`, `inv.rs`, `ldl.rs`, `lu.rs`, `lu_factor.rs`, `lu_solve.rs`, `matrix_norm.rs`, `matrix_power.rs`, `qr.rs`, `slogdet.rs`, `solve_general.rs`, `solve_symmetric.rs`, `solve_triangular.rs`, `vector_norm.rs`. `tests/tmp_l2*.rs` are gitignored scratch (`.gitignore:10: tmp*`), not tests.
- Profile §8 command for doctests: `RUST_BACKTRACE=1 RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`; examples in these anchors should prefer Faer for the standard bare forms, and name a concrete tested device/feature for BLAS-only forms (the L2 dev-dependency enables `openblas`).

---

## 2. Public types: `EigResult`, `EigSide`, `Homogeneous`

All at HEAD in `L2/traits_def.rs`. (Working-tree edits already exist; re-check after commit.)

### 2.1 `EigResult<W, VL, VR>`

- Definition: `L2/traits_def.rs:211-215`, fields `eigenvalues: W`, `left: VL`, `right: VR`; **no derives** (`Debug`/`Clone` etc. are not derived), no bounds on the parameters, no per-field doc comments at HEAD.
- Type doc `:195-210`: "Result of a general (non-Hermitian) eigenproblem: the eigenvalues `W` and the left (`VL`) and right (`VR`) eigenvector blocks... One type describes every form of [`eig`]: `W` is the spectrum (the homogeneous form carries `(alpha, beta)` instead)... `left` is `None` on the faer device (right eigenvectors only), and every side that was not requested is `None`." It lists the conversions and links `eig`, `eigvals`, `EigSide`.
- Conversions (all four; no others):
  1. `From<(W, VL, VR)> for EigResult<W, VL, VR>` — `L2/traits_def.rs:217-221`; infallible.
  2. `From<EigResult<W, VL, VR>> for (W, VL, VR)` — `:223-227`; infallible, type-preserving.
  3. `From<EigResult<W, Option<T>, Option<T>>> for (W, T)` — `:229-245`; doc `:230-235`; accepts `(Some(v), None)` or `(None, Some(v))` (`:239-240`); panics:
     - both present: `"EigResult: both eigenvector sides are present; convert to (W, T, T) instead"` (`:241`)
     - neither present: `"EigResult: no eigenvector side is present; read `eigenvalues` directly"` (`:242`)
  4. `From<EigResult<W, Option<T>, Option<T>>> for (W, T, T)` — `:247-263`; doc `:248-252`; accepts `(Some(vl), Some(vr))` (`:256`); panics:
     - only left: `"EigResult: only the left eigenvectors are present; convert to (W, T) instead"` (`:257`)
     - only right: `"EigResult: only the right eigenvectors are present; convert to (W, T) instead"` (`:258`)
     - neither: `"EigResult: no eigenvector side is present; read `eigenvalues` directly"` (`:259`)
- A `(W, Option<T>, Option<T>)` result therefore supports both `(W, T)` and `(W, T, T)` conversions; the `(W, VL, VR)` tuple conversion works for any `VL`/`VR` (e.g. `Option` fields). `eig((a, EigSide::Both))` gives `(w, vl, vr)` via `(W, T, T)`; default/Right/None give `(W, T)` only when exactly one side is `Some`; `EigSide::None` must use `.eigenvalues` (or tuple of three Options).
- Existing tests: `SHARED/func_f64/eig.rs:744-761` (successful conversions for Both/Left/Right), `:762-770` (pair rejects both, `should_panic`), `:784-798` (pair rejects none, message check), `:800-808` (triple rejects left, `should_panic`), `:810-825` (triple rejects right, message check), `:827-842` (triple rejects none, message check); c64 twins at `func_c64/eig.rs:759-858`.
- Note the docs at HEAD are already structurally compliant for the type floor; the working-tree expansion (see §11.3) adds field/shape/ownership/consistency detail.

### 2.2 `EigSide`

- Definition `L2/traits_def.rs:264-332`:
  - doc `:264-278`; `#[non_exhaustive]` `:279`; derives `Debug, Clone, Copy, PartialEq, Eq, Default` `:280`.
  - Enum `:281-291`: variants `None` (`:283`), `Left` (`:285`), `Right` (`:287`, `#[default]`), `Both` (`:290`). Default = `Right` (`:287`).
  - `EigSide::wants_left()` `:293-297`: `Left | Both`; `wants_right()` `:299-303`: `Right | Both`.
  - `TryFrom<&str>` `:305-316`: accepts only `"none"`, `"left"`, `"right"`, `"both"`; anything else: `rstsr_error!(InvalidValue, "invalid eig side '{s}'")` (`:313`).
  - `FromStr` `:318-323` delegates to `TryFrom<&str>`, so `s.parse::<EigSide>()` works and has `Err = Error`.
  - `From<FlagSide>` `:325-332`: `FlagSide::L → Left`, `FlagSide::R → Right`. `FlagSide` is defined at `rstsr-common/src/flags.rs:226-233` (`#[repr(u8)]`, derives `Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize`, variants `L`, `R`); there is no flag for `None`/`Both`.
- Doc claims at HEAD: default `Right` is "the NumPy `eig` convention"; `Left` is "the SciPy `left=True, right=False` form"; "On the BLAS devices `eig` accepts the enum, the `"none"/"left"/"right"/"both"` strings, and `FlagSide::L/R` in the side slot; the faer device takes the bare `eig(a)` (right eigenvectors) only." (`:266-273`). This omits that CUDA/HIP also accept the spellings syntactically and refuse `Left`/`Both` at run time with `UnImplemented`; the working-tree edit updates this.
- Note `EigSide` is used by both `eig` and (via `EigSide::None`) `eigvals`; `eigvals` has no user-facing side slot.

### 2.3 `Homogeneous`

- Definition `L2/traits_def.rs:334-346`: unit struct `pub struct Homogeneous;`, derives `Debug, Clone, Copy, Default, PartialEq, Eq` (`:345-346`); no methods; passed by value as a tuple element.
- Doc `:334-344`: marker for SciPy `homogeneous_eigvals=True`; `(alpha, beta)` pair "stacked on a new second-to-last axis (shape `(..., 2, M)`, `(2, M, ...)` under a column-major device)"; standard beta identically 1; generalized is LAPACK `(alpha, beta)` (singular `b` gives `beta(j)=0`, "without an `inf` appearing" in homogeneous form). HEAD says "(BLAS devices only)" in the first line, which is inaccurate for CUDA/HIP standard homogeneous; the writer's working-tree edit replaces it with "implemented by the CPU BLAS devices and by CUDA/HIP, and it has no `DeviceFaer` form" (still should qualify CUDA/HIP standard only; generalized homogeneous on CUDA/HIP is UnImplemented).
- Forms using it: `eig((a, Homogeneous))`, `eig((a, side, Homogeneous))`, `eig((a, b, Homogeneous))`, `eig((a, b, side, Homogeneous))`; `eigvals((a, Homogeneous))`, `eigvals((a, b, Homogeneous))` (§3). Positional tuple rules are implemented in `L2/blas_impl/eig.rs` and `L2/blas_impl/eigvals.rs`.

---

## 3. Call forms and overload surface

### 3.1 `eig` — 16 impl families, positional tuple forms

The Rust API is tuple-based; there are no named arguments or builders for `eig`/`eigvals`. Positional order is `a, b, side, homogeneous` (the module doc `L2/blas_impl/eig.rs:24-29` lists them). Expanded:

| # | Call form | Meaning | Family impl (CPU `L2/blas_impl/eig.rs`) | Device availability |
|---|---|---|---|---|
| 1 | `eig(a)` | standard, right vectors | bare `Tr` (delegates to #3 with `Right`), `:147-158` | Faer ✅ (bare only); CPU ✅; CUDA/HIP ✅; CpuSerial ❌ |
| 2 | `eig((a, EigSide::…))` | standard, chosen sides | `(Tr, EigSide)`, `:74-104` | CPU ✅ (all); CUDA/HIP only Right/None (Left/Both → `UnImplemented`); Faer ❌ compile |
| 3 | `eig((a, "none"|"left"|"right"|"both"))` | standard, chosen sides | `(Tr, &str)`, `:159-177` | same as #2 (valid string → enum; invalid → `InvalidValue` before device logic) |
| 4 | `eig((a, FlagSide::L|R))` | standard, left/right | `(Tr, FlagSide)`, `:178-197` | CPU ✅; CUDA/HIP `L` → `UnImplemented`, `R` ✅; Faer ❌ compile |
| 5 | `eig((a, Homogeneous))` | standard, right + `(alpha,beta)` | `(Tr, Homogeneous)`, `:198-216` | CPU ✅; CUDA/HIP ✅; Faer ❌ compile |
| 6 | `eig((a, side, Homogeneous))` | standard, chosen sides + `(alpha,beta)` | `(Tr, EigSide, Homogeneous)`, `:106-135` | CPU ✅; CUDA/HIP Right/None ✅, Left/Both `UnImplemented`; Faer ❌ |
| 7 | `eig((a, &str, Homogeneous))` | same, string side | `(Tr, &str, Homogeneous)`, `:217-235` | same as #6 |
| 8 | `eig((a, FlagSide, Homogeneous))` | same, flag side | `(Tr, FlagSide, Homogeneous)`, `:236-254` | CPU ✅; CUDA/HIP `R`/`L` as #6; Faer ❌ |
| 9 | `eig((a, b))` | generalized, right vectors | `(TrA, TrB)`, `:369-380` (delegates to #11 with `Right`) | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ compile |
| 10 | `eig((a, b, EigSide))` | generalized, chosen sides | `(TrA, TrB, EigSide)`, `:256-300` | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ |
| 11 | `eig((a, b, "none"|…))` | generalized, string side | `(TrA, TrB, &str)`, `:381-421` | CPU ✅ (valid string); CUDA/HIP `UnImplemented` for any valid side incl. `"none"`/`"right"`; invalid string → `InvalidValue` first; Faer ❌ |
| 12 | `eig((a, b, FlagSide))` | generalized, flag side | `(TrA, TrB, FlagSide)`, `:422-464` | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ |
| 13 | `eig((a, b, Homogeneous))` | generalized, right + pair | `(TrA, TrB, Homogeneous)`, `:465-483` | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ |
| 14 | `eig((a, b, EigSide, Homogeneous))` | generalized, sides + pair | `(TrA, TrB, EigSide, Homogeneous)`, `:301-336` | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ |
| 15 | `eig((a, b, &str, Homogeneous))` | generalized, string + pair | `(TrA, TrB, &str, Homogeneous)`, `:484-522` | CPU ✅; CUDA/HIP `UnImplemented` (valid string); Faer ❌ |
| 16 | `eig((a, b, FlagSide, Homogeneous))` | generalized, flag + pair | `(TrA, TrB, FlagSide, Homogeneous)`, `:523-543` | CPU ✅; CUDA/HIP `UnImplemented`; Faer ❌ |

- Exact row line numbers in `L2/blas_impl/eig.rs` for every family: #2 `:82` (`impl` line), #6 `:113`, #1 `:147`, #3 `:166`, #4 `:185`, #5 `:204`, #7 `:223`, #8 `:242`, #10 `:277`, #14 `:321`, #9 `:369`, #11 `:401`, #12 `:433`, #13 `:465`, #15 `:497`, #16 `:529`.
- CUDA/HIP twin family starts (`CUDA/linalg/func_impl/eig.rs`): `:46`, `:77`, `:111`, `:131`, `:151`, `:171`, `:191`, `:211`, `:247`, `:290`, `:337`, `:370`, `:403`, `:436`, `:469`, `:502` in the same order. They are compiled against `EigAPI<DeviceCuda>` (and `DeviceHip` is the alias), with only `blas_impl_eig_f` and the CUDA-standard walker behind them.
- Faer (`L2/faer_impl/eig.rs:101-123`): only `EigAPI<DeviceFaer>` for `Tr` = `&TensorAny<…>`, `TensorView`, or `Tensor`; `Out = EigResult<Tensor<…, D::SmallerOne>, Option<Tensor<…, D>>, Option<Tensor<…, D>>>`; returns `left: None, right: Some(v)`. There is no `(a, side)`/`Homogeneous`/`b` impl and no `TensorMut` row.
- Exact top-level `eig` signatures (`L2/blas_impl/eig.rs`): `blas_impl_eig_f<T>(a: TensorReference<T,DeviceBLAS,IxD>, b: Option<...>, side: EigSide, homogeneous: bool)` `:52-70`; there is no public `eig` function in L2 besides the generated `traits_def` one. The panic anchor's error is unwrapped by `rstsr_unwrap` (§8.1).

### 3.2 `eigvals` — 4 impl families, no side slot

`EigvalsAPI` is implemented for:

| # | Call form | Meaning | CPU (`L2/blas_impl/eigvals.rs`) | CUDA/HIP (`CUDA/linalg/func_impl/eigvals.rs`) | Faer |
|---|---|---|---|---|---|
| 1 | `eigvals(a)` | standard spectrum | bare `Tr` `:60-73` | `:39-59` | ✅ `:57-69` |
| 2 | `eigvals((a, Homogeneous))` | standard `(alpha,beta)` | `(Tr, Homogeneous)` `:82-95` | `:61-81` | ❌ compile |
| 3 | `eigvals((a, b))` | generalized spectrum | `(TrA, TrB)` `:119-134` | `:98-131` | ❌ compile |
| 4 | `eigvals((a, b, Homogeneous))` | generalized `(alpha,beta)` | `(TrA, TrB, Homogeneous)` `:155-170` | `:133-172` | ❌ compile |

- There are **no** `(a, EigSide)`, `(a, &str)`, `(a, FlagSide)` impls for `eigvals`; `eigvals` always calls the walker with `EigSide::None` (`L2/blas_impl/eigvals.rs:34-49`; `CUDA/linalg/func_impl/eigvals.rs:16-30`). `eigvals_f` returns the bare spectrum tensor (`Tensor<Complex<T::Real>, …, D::SmallerOne` or `D` homogeneous), **not** `EigResult`.
- CUDA/HIP generalized rows compile but return `UnImplemented` at run time because the shared walker checks `b.is_none()` first (`CUDA/linalg/ref_impl_blas.rs:210-215`); `eigvals((a,b,Homogeneous))` is likewise refused. Tested: `SHARED/func_f64/eigvals.rs:77-80`, `SHARED/func_f64/eig.rs:717-730` via `eig_generalized_supported()`.
- `eigvals` static-dim rank check: `check_static_generalized_ranks(..., "eigvals")` at `L2/blas_impl/eigvals.rs:131` and `:167`; CPU `eig` uses `"eig"` (`L2/blas_impl/eig.rs:293`, generalized side family; homogeneous family also calls it — read exact line in the generalized homogeneous impl, around `:337`). CUDA/HIP do not call `check_static_generalized_ranks` anywhere in their `func_impl/eig.rs`/`eigvals.rs` (grep returns no hits), so for CUDA/HIP a static-rank mismatch is preempted by `UnImplemented`.

### 3.3 Operand kinds (`Tr`/`TrA`/`TrB`)

- CPU/CUDA/HIP (all matrix slots): `&TensorAny<Ra, T, Device, D>`, `TensorView<'a, T, Device, D>`, `Tensor<T, Device, D>`, `TensorMut<'a, T, Device, D>`; CPU generalized has all 4×4 = 16 `(TrA, TrB)` combinations (rows at `L2/blas_impl/eig.rs:256-276`, `:302-321`, ...); `eigvals` generalized likewise 16 rows (`L2/blas_impl/eigvals.rs:100-118,136-154`).
- `&TensorAny` is read-only (view), `TensorView` borrowed read-only, `Tensor` owned and consumed, `TensorMut` mutable view (`view_mut()`).
- Mixed dtypes for `a` vs `b` are not implemented: each generalized impl fixes a single `T` for both, so `eig((a_f64, b_f32))`/`eig((a_c64, b_f64))` are compile errors. Same for `eigvals`.
- Faer: only the first three operand kinds (`&TensorAny`, `TensorView`, `Tensor`) for both `eig` and `eigvals` (`L2/faer_impl/eig.rs:101-106`; `eigvals.rs:51-56`); no `TensorMut`. A mutable `Tensor` can still be passed as a shared reference (`&a`), which is the read-only form.
- Static-dim bounds: all `(Tr, EigSide)`/`eigvals Tr` impls require `D: DimAPI + DimSmallerOneAPI` and `D::SmallerOne: DimAPI`; homogeneous standard impls also carry those bounds even though their output stays `D`; generalized impls require `DA: DimAPI + DimSmallerOneAPI`, `DA::SmallerOne: DimAPI`, `DB: DimAPI`. `DimSmallerOneAPI` is implemented for `IxD` and `Ix1`…`Ix9`, **not `Ix0`** (`rstsr-common/src/layout/dim.rs:113-137`). Consequence: 0-D static (`Ix0`) calls do not compile; 1-D static (`Ix1`) calls compile and fail at run time with the `<2 dimensions` `InvalidLayout` (below). Faer has the same bounds (`L2/faer_impl/eig.rs:107-111`; `eigvals.rs:59-62`).
- Static vs dynamic typing of results: with static `a: IxN`, `eig`'s `w` is `Ix(N-1)` and vectors `IxN`; `eigvals` `w` is `Ix(N-1)`; homogeneous keeps rank `IxN` for the spectrum. With dynamic `a: IxD`, outputs are `IxD` and rank follows runtime broadcasting. CUDA/HIP mirror CPU (`CUDA/linalg/func_impl/eig.rs:46-107`, `:247-336`; `eigvals.rs:39-172`).

### 3.4 Side string and flag details

- Strings: exact lowercase `"none"`, `"left"`, `"right"`, `"both"`; no aliases; invalid → `InvalidValue` `"invalid eig side '{s}'"` (`L2/traits_def.rs:305-316`). This conversion runs in the `(Tr, &str)`/`(TrA, TrB, &str)` wrapper before device checks, so `eig_f((a, "diagonal"))` returns `InvalidValue` even on CUDA/HIP, while `eig_f((a, "left"))` returns `UnImplemented` on CUDA/HIP.
- `FlagSide::L`/`R` map to `Left`/`Right`; no flag for `None`/`Both`.
- `EigSide::None` is the only way to request no vectors on `eig`; it returns `EigResult { left: None, right: None }` and is accepted by all BLAS/CUDA/HIP devices (including CUDA/HIP standard). `eig(a)` and `eig(vals, side=` etc.) no builder-style options exist.
- Defaults: bare `eig(a)` = `Right`; bare generalized `eig((a,b))` = `Right`; `eig((a, Homogeneous))` = `Right + homogeneous`; `eigvals` = `None` (no vectors). Verified in impl bodies: `L2/blas_impl/eig.rs:154-157`, `:207-210`, `:374-377`, `:470-473`; `CUDA/linalg/func_impl/eig.rs:119-122`, `:178-181`, `:346-349`, `:444-447`.

---

## 4. Shapes, matrix axes, batch broadcasting, order, empty cases

### 4.1 Matrix axes and resulting shapes

- Stack convention (`L2/stack.rs:15-24`; Faer twin `L2/faer_impl/batch.rs:38-45`): the matrix axes are the **last two** shape axes under `RowMajor` and the **first two** under `ColMajor`; all remaining axes are batch. `L2/stack.rs:27-32` (`stack_shape`): RowMajor = `[batch, inner]`, ColMajor = `[inner, batch]`. `StackLayout::new` splits a layout with the same rule (`:54-68`; `:40-48`).
- Therefore (`n` = matrix order, `B` = broadcast batch shape):
  - standard `eig` spectrum: RowMajor `(B..., n)`, ColMajor `(n, B...)`;
  - standard homogeneous spectrum: RowMajor `(B..., 2, n)`, ColMajor `(2, n, B...)` (the `2` axes are the innermost two under RowMajor and the first two under ColMajor; alpha is the first of the pair axes, beta the second: `L2/ref_impl_blas.rs:301-317`, `:461-478`, `L2/stack.rs:27-32`);
  - eigenvectors (`left`, `right`) when present: RowMajor `(B..., n, n)`, ColMajor `(n, n, B...)`; matrix rows/columns keep their meaning within each slice (`assert_slot_relation` indexes `v.i((i,j))` on a 2-D slice, `SHARED/func_f64/eig.rs:154-183`);
  - `eigvals`: same spectrum shapes; bare tensor, not `EigResult`;
  - single 2-D input: `B = []`, so all orders give the same shapes `(n)`, `(2,n)`, `(n,n)` and indexing `w[[j]]`, `w[[0,j]]`/`w[[1,j]]`, `right[[i,j]]`.
- Examples/tests: `SHARED/func_f64/eig.rs:556-643` builds a `(2,3,5,5)` stack in both orders and asserts output shapes via `stack_shape`; homogeneous indexing under both orders is explicit at `:588-600` (`RowMajor`: `i((..,..,0,..))` alpha, `i((..,..,1,..))` beta; `ColMajor`: `i((0,..))` alpha, `i((1,..))` beta). `SHARED/func_f64/eigvals.rs:111-182` does the same for `eigvals` (incl. `(2,0)` and `[2,0]` homogeneous empty shapes).
- The module docs state the convention: `L2/blas_impl/eig.rs:4-15`; `L2/blas_impl/eigvals.rs:4-14`; Faer `L2/faer_impl/eig.rs:4-16`.

### 4.2 Batch broadcasting for generalized `eig`/`eigvals`

- The walker broadcasts only the **batch** shapes of `a` and `b`; the matrix shapes must be identical (`inner_a == inner_b`). `batch_out = broadcast_shapes_f(&[a.batch, b.batch], order)` (`L2/ref_impl_blas.rs:433-436`); broadcast failure is `InvalidLayout "Broadcasting failed."` (`rstsr-common/src/layout/broadcast.rs:69`).
- RowMajor aligns batch shapes from the right; ColMajor aligns from the left (`rstsr-core/src/tensor/manipulation/broadcast.rs:46-75`; `rstsr-common/src/layout/broadcast.rs:31-37` reverses for ColMajor). Example from module doc: under ColMajor, a `b` of shape `(M, M, k)` pairs with the first batch axis of `a` (`L2/blas_impl/eig.rs:6-8`). For a `(2,3)` batch under RowMajor, a `b` with batch `(3)` broadcasts along the last axis; under ColMajor, a `b` with batch `(2)` broadcasts along the first (`SHARED/func_f64/eig.rs:652-680`; `eigvals.rs:119-148`). A one-axis `b` of shape `(M,M,2)` under ColMajor pairs with the first batch axis (and its `(M,M,2)` shape means the first matrix axis is `M`, second `M`, third is batch `2`, consistent with the matrix-first rule).
- Result batch shape always follows the device order (`stack_shape`); e.g. `eig((a_2x3_stack, b_3batch))` RowMajor spectrum `(2,3,n)`, ColMajor `(n,2,3)`.
- Output elements of broadcast `b` are copied per output slice (`L2/ref_impl_blas.rs:507-518`); see §7.
- No broadcasting on CUDA/HIP is ever exercised for generalized `eig` because the form is refused before `b` conversion; the CPU implementation is the only executable broadcast path.

### 4.3 Minimum dimensions and squareness

- Any input with fewer than 2 dimensions (for `a` or for `b`) fails `StackLayout::new` with `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"` (`L2/stack.rs:20-25`; Faer `L2/faer_impl/batch.rs:40`). On CPU/CUDA/HIP this is checked for `a` after its conversion and before its square check; for `b` after `b` conversion, and only if `a` passed its square check (`L2/ref_impl_blas.rs:404-432`). On CUDA/HIP, generalized requests are refused earlier.
- Square check:
  - CPU/CUDA/HIP walker: `InvalidLayout` `"{entry}: matrix a must be square, got {m}x{n}"` (`L2/ref_impl_blas.rs:407-414`; `CUDA/linalg/ref_impl_blas.rs:217-225`), where `entry` is `"eig"` or `"eigvals"`. Test: `SHARED/func_f64/eig.rs:635-640` maps dynamic 1-D input to an `InvalidLayout`; non-square `[3,4]` returns `Err`; `SHARED/func_f64/eigvals.rs:178-181`.
  - Faer: `InvalidLayout` `"eig: the matrix must be square, got {m}x{n}"` / `"eigvals: the matrix must be square, got {m}x{n}"` (`L2/faer_impl/eig.rs:73-74`; `eigvals.rs:34-35`); note "the matrix", not "matrix a", and no entry wrapper.
  - Generalized `b` matrix shape: CPU walker checks `inner_a == inner_b`; on mismatch `InvalidLayout` `"{entry}: a and b must share the matrix shape, got {:?} vs {:?}"` (`L2/ref_impl_blas.rs:419-427`). So a non-square `b` alongside square `a` gets this message, not a "B must be square" error. `b` with fewer than 2 dims gets the `<2 dimensions` message. Tests: `SHARED/func_f64/eig.rs:730-740` (mismatched matrix sizes, non-square a/b, 1-D b) and `eigvals.rs` generalized parity tests.
  - Direct builders (not the user-facing entries) have their own messages: `BT/lapack_eig/geev.rs:63` `"Lapack GEEV: A must be square, got {n} x {m}"`; `BT/lapack_eig/ggev.rs:81-82` `"Lapack GGEV: A must be square, got {n} x {m}"` / `"Lapack GGEV: B must be {n} x {n}"`; CUDA `CUDA/linalg/lapack_eig/geev.rs:87` `"Lapack GEEV: A must be square, got {n} x {m}"`. The walker normally reaches the square check first, so these builder messages are for direct builder users/tests.
- Static-rank generalized check (CPU/CUDA?):
  - `check_static_generalized_ranks` (`L2/ref_impl_blas.rs:348-363`): if `a` has a static rank and `b.ndim() > a.ndim()`, `InvalidLayout` `"{entry}: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is {ndim_a}-D, b is {ndim_b}-D); use dynamic dims"`. Called by CPU static generalized impls (`L2/blas_impl/eig.rs:293` for `(TrA, TrB, EigSide)`, and in the homogeneous generalized family around `:337`; `L2/blas_impl/eigvals.rs:131,167`). Test: `SHARED/func_f64/eig.rs:844-881` (Ix2 `a` with Ix3 `b` fails for four forms with "more batch axes"; dynamic call broadcasts to `(2,4)`). Note: the check is about **total** dimensionality (batch rank comparison); `b` with equal rank is allowed and may still broadcast (e.g. a batch `(3)` with b batch `(1,3)` would have b one rank higher and be rejected; equal-rank broadcasts are allowed).
  - CUDA/HIP do **not** call this check; the CUDA/HIP generalized impls call the walker, which returns `UnImplemented` first. So the same static-rank input yields `UnImplemented` on CUDA/HIP and the `InvalidLayout` rank error on CPU.
  - For dynamic `a` (`IxD`), `static_ndim_a` is `None`, so `b` may have more axes and broadcasting is allowed; result rank is dynamic.

### 4.4 Empty inputs

- CPU/CUDA/HIP walker: after shape checks and output allocation, `if n == 0 || n_batch == 0 { return Ok((w, vl, vr)); }` (`L2/ref_impl_blas.rs:437-443`); the drivers are not called. Outputs are zero-filled (`eig_outputs` uses `zeros_f`, `L2/ref_impl_blas.rs:319-346`). `eig`/`eigvals` shapes:
  - `(B..., 0, 0)` → standard spectrum `(B..., 0)`, homogeneous `(B..., 2, 0)` RowMajor; vectors `(B..., 0, 0)`; ColMajor puts inner axes first.
  - batch containing a 0 (e.g. `(0, n, n)`, `(3, 0, n, n)`) → zero elements, shapes retain batch axes as far as `stack_shape`; drivers not called.
  - Tests: `SHARED/func_f64/eig.rs:621-633` (`(3,0,0)` RowMajor→`(3,0)`; and `(0,n,n)` under both orders); generalized `:719-728`; `eigvals.rs:171-176`; Faer code path `L2/faer_impl/eig.rs:76-81`, `eigvals.rs:37-40` (zero-size/empty batch returns zero-filled and skips faer); shared tests do not run against Faer.
- CUDA/HIP exception: refusal check on unsupported forms happens **before** the empty check, so `eig((empty, EigSide::Left))`, `eig((empty, empty))`, `eigvals((empty, empty))` return `UnImplemented`, not empty outputs (`CUDA/linalg/ref_impl_blas.rs:210-215`; tested `ENTRY/test_linalg_eig.rs:72-80`). Standard `eig`/`eigvals` on empty returns zeros (`eig` is not directly tested for empty on CUDA; `eigvals` is: `ENTRY/test_linalg_eig.rs:70-71`; source `CUDA/linalg/ref_impl_blas.rs:228-238`).
- Faer has no generalized/left forms; standard empty returns zero-filled outputs (`L2/faer_impl/eig.rs:76-81`; `eigvals.rs:37-40`); untested by the Faer suite.
- Homogeneous standard beta on empty is not materialized (no elements); on nonempty it is `ones_f`/`Complex::one` (`L2/ref_impl_blas.rs:472-476`; CUDA `CUDA/linalg/ref_impl_blas.rs:246-253`).

### 4.5 Result layout/order

- Outputs are freshly allocated with `zeros_f` using `stack_shape(..., order)` (`L2/ref_impl_blas.rs:340-345`; CUDA `:230-236`; Faer `:78-85`), i.e. in the device default order, not in the caller's input order; they are not views of the input. For Faer, eigenvector components are made contiguous in the device default order before assignment (`L2/faer_impl/eig.rs:58`). Results are written slice-by-slice (`assign_f`), so no padding from a padded input is preserved. No test asserts output strides for `eig`; source-derived.

---

## 5. Device support matrix

| Capability | `DeviceFaer` (feature `faer`) | 6 CPU BLAS (`OpenBLAS`, `MKL`, `BLIS`, `AOCL`, `Accelerate`, `KML`) | `DeviceCuda` / `DeviceHip` (shared source) | `DeviceCpuSerial` |
|---|---|---|---|---|
| `eig(a)` standard, right | ✅ (bare only; `L2/faer_impl/eig.rs:101-123`) | ✅ | ✅ (`CUDA/linalg/func_impl/eig.rs:111-129`) | ❌ no impl |
| `eig(a)`, `EigSide::None/Right` | `None` only bare; no side slot | ✅ | ✅ | ❌ |
| `eig((a, EigSide::Left/Both))` | ❌ compile (no impl) | ✅ | ❌ runtime `UnImplemented` | ❌ compile |
| `eig((a, "left"/"both"))`, `FlagSide::L` | ❌ compile | ✅ | ❌ runtime `UnImplemented` | ❌ compile |
| `eig((a, Homogeneous))` / side+Homogeneous | ❌ compile | ✅ | ✅ standard only (Right/None; Left/Both refused) | ❌ compile |
| `eig((a, b, …))` generalized | ❌ compile | ✅ all 8 generalized forms | ❌ runtime `UnImplemented` (all forms, incl. empty) | ❌ compile |
| `eigvals(a)` | ✅ `L2/faer_impl/eigvals.rs:51-69` | ✅ | ✅ | ❌ |
| `eigvals((a, Homogeneous))` | ❌ compile | ✅ | ✅ | ❌ |
| `eigvals((a, b, …))` | ❌ compile | ✅ | ❌ runtime `UnImplemented` | ❌ compile |
| `TensorMut` input | ❌ compile (no row) | ✅ in-order overwritten; off-order work buffer | ✅ same as CPU for CUDA; HIP preserves in-order buffer | ❌ |
| stacks (`ndim > 2`) | ✅ source (`L2/faer_impl/eig.rs:65-99`); only 2-D tested | ✅ tested both orders | ✅ source; `test_eig_nd` runs on devices with Xgeev | ❌ |
| empty input | ✅ source; untested | ✅ tested | ✅ standard tested; unsupported forms refuse before empty | ❌ |
| dtypes | `T: ComplexField` (f64/c64 tested; f32/c32 source-eligible) | effective f32, f64, `Complex<f32>`, `Complex<f64>` | f32, f64, `Complex<f32>`, `Complex<f64>` | — |
| output dtype | `Complex<T::Real>` | `Complex<T::Real>` | `Complex<T::Real>` | — |
| result type `eig` | `EigResult` with `left:None, right:Some` | `EigResult` as requested | `EigResult`; `left` always `None`; `right` only if requested | — |
| error types | `InvalidLayout` (shape/ndim), `FaerError` (EVD/nonfinite) | `InvalidLayout`, `DeviceMismatch`, `InvalidValue`, `MemoryError`, panic anchor | `UnImplemented` (forms/Xgeev), `InvalidLayout`, `InvalidValue` (`linalg_check_info`), poison-by-default | — |

Details:

- **Faer**:
  - Implemented in `L2/faer_impl/eig.rs` (123 lines) and `eigvals.rs` (69 lines), behind `feature = "faer"` (`L2/lib.rs:10-11`).
  - Inputs are read-only: `IntoFaer for TensorView` builds a zero-copy `MatRef` from pointer/offset/strides (`rstsr-core/src/device_faer/conversion.rs:10-27`); no mutation, no work buffer, no `TensorMut` impl.
  - Stacked support exists in source (`batch_and_matrix_shape`, `map_stack_slices2`, `with_parallel`: `L2/faer_impl/eig.rs:71-98`; `L2/faer_impl/batch.rs:38-50`, `:17-29`); only 2-D single-matrix `f64`/`c64` 1024×1024 is tested (`L2/tests/test_faer_func/func_f64.rs:95-140`; `func_c64.rs:88-133`).
  - Eigen-decomposition uses faer `a.into_faer().eigen()` (`L2/faer_impl/eig.rs:54`), error mapped to `FaerError "Faer Eigen error: {e:?}"`; `eigvals` uses `.eigenvalues()` (`eigvals.rs:22`). Faer rejects non-finite input in its EVD (`faer-0.24.4/src/linalg/evd/mod.rs:1016-1021` returns `EvdError::NoConvergence`).
  - Result eigenvalues: `result.S().column_vector().into_rstsr().to_owned().change_device_f(&device)` (`eig.rs:59`); eigenvectors: `result.U().into_rstsr().into_contig(device.default_order()).change_device_f(&device)` then `normalize_columns` (`:58-60`); eigenvalues 1-D; stack assembled by `assign_f` into fresh `zeros_f`.
  - Output dtype for `eigvals` is also `Complex<T::Real>` (`eigvals.rs:23,63`); `eigvals` is a bare tensor.
- **CPU BLAS (six)**:
  - Shared source is symlinked into each crate as `src/linalg_auto_impl/eig.rs` and `eigvals.rs`; modules gated on the crate's `linalg` feature (`crates-device/rstsr-openblas/src/lib.rs:14-15`; same layout in the others). The six are compiled against their own `DeviceBLAS` alias (`crates-device/rstsr-openblas/src/lib.rs:28` per summary; `linalg_auto_impl` files include `use crate::DeviceBLAS;`).
  - `LapackDriverAPI<T>` is implemented for `f32`, `f64`, `Complex<f32>`, `Complex<f64>` in all six (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-19`); GEEV/GGEV drivers exist as real files under each crate's `driver_impl/lapack/eig/{geev,ggev}.rs`; OpenBLAS and MKL additionally have `driver_impl/lapacke/eig/{geev,ggev}.rs` selected by the optional `lapacke` feature (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:3-6`; `crates-device/rstsr-openblas/Cargo.toml:43-44`; `rstsr-mkl/Cargo.toml:38-39`), BLIS/AOCL/Accelerate/KML only `lapack`.
  - Traits required by the general dispatch: `LapackDriverAPI<T>` = `GEEVDriverAPI<T> + GGEVDriverAPI<T>` (`BT/trait_def.rs:100-130` per prior inspection).
  - `eig`/`eigvals` run GEEV/GGEV via `BT/lapack_eig/geev.rs` and `ggev.rs`; per-slice thread count is set to the current pool (`L2/ref_impl_blas.rs:185-187`, `:232-235`).
  - All six share the same conformance tests (symlinked `tests/linalg_func/func_f64/eig.rs`, `eigvals.rs`, and c64 twins).
- **CUDA/HIP**:
  - `DeviceHip` is `DeviceCuda`; `HIP/src/{linalg,driver_impl,cusolver_wrap}` are symlinks to CUDA's (`ls -ld` verified); `DeviceHip` alias at `crates-device/rstsr-hip/src/lib.rs:81` and `crates-device/rstsr-hip/src/prelude.rs:71`.
  - Route: `cusolverDnXgeev` / `cusolverDnXgeev_bufferSize` (`CUDA/cusolver_wrap/x_symbol.rs:240-241`; HIP renames to `hipsolverDnXgeev`, `:668-677`), availability probe `geev_available()` (`:305-313`) and entry resolution `geev_entry()` (`:363-371`); CUDA requirement "CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer" (`:256`), HIP "hipSOLVER generic Xgeev support" (`:258`). CUDA default builds probe the loaded library; `dynamic-linking` links Xgeev only under a CUDA 12.8+ cudarc pin (`CUDA/linalg/doc.md:49-54`; `CUDA/cusolver_wrap/x_symbol.rs:520-522`); HIP dynamic-linking cannot link the generic declarations and refuses standard eig/eigvals (`crates-device/rstsr-hip/support.md:753-765`).
  - Only standard GEEV builder exists (`CUDA/linalg/lapack_eig/geev.rs`); there is no CUDA GGEV builder or driver (`ls CUDA/linalg/lapack_eig` → `mod.rs`, `geev.rs`; `CUDA/driver_impl/cusolver/eig/` → `mod.rs`, `xgeev.rs`).
  - CUDA/HIP walker: `CUDA/linalg/ref_impl_blas.rs:195-266`; it handles one `a` only, no broadcast, and uses `overwritable_convert_with_order` for `a`; for `right = side.wants_right()`, it runs GEEV per slice with `ref_impl_eig_simple_with_info_f` (`:160-178`), writes outputs (`w`, and homogeneous alpha + `ones_f` beta, and `vr`), and reports `info` on the w-slice and vr-slice (`:244-263`).
  - Compute policy applies: CUDA/HIP cuSOLVER drivers run under `run_cusolver_with_rules` (`CUDA/driver_impl/cusolver/eig/xgeev.rs:349-357`; `CUDA/cusolver_wrap/gate.rs:66-100`). CUDA default Effective and Pedantic solve `geev` in all four dtypes; a sole `Reduced(Tf32)` rule keyed by the input type exhausts the rule list with `rule#0`/`Effective` guidance, and `[Reduced(Tf32), Pedantic]` serves it (`ENTRY/test_linalg_policy.rs:722-776`). HIP hipSOLVER accepts Effective only (`crates-device/rstsr-hip/support.md:725-736`; `CUDA/linalg/hip-doc.md:5-7`), so non-Effective rules are refused at the rule gate.
  - CUDA/HIP mutable behavior: cuSOLVER destroys an in-order mutable A; hipSOLVER leaves it intact. Test predicates: CUDA `eig_mutable_input_destroyed() → true` (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:100-103`; c64 `:102-105`); HIP `→ false` (`.../rstsr-hip/tests/linalg_func/func_f64/mod.rs:99-102`; c64 `:94-97`); entry test `ENTRY/test_linalg_eig.rs:96-112` checks the mutable `A` pointer is unchanged on both (in-place buffer identity), not that pre-call values survived. Shared `test_eig_overloads`/`test_eig_nd` skip the "destroyed" content assertion on HIP via the predicate (`SHARED/func_f64/eig.rs:464-483`, `:615-618`).
- **`DeviceCpuSerial`** has `EigAPI`/`EigvalsAPI` none: no `linalg_auto_impl`, no `EigAPI` impl in `rstsr-native-impl`/`rstsr-core`; `DeviceCpu = DeviceFaer` only under `faer_as_default`.
- **CUDA/HIP test gating**: entry tests call `require_geev!()` which returns early if no device is visible or `geev_available()` is false (`ENTRY/main.rs:33-44`); shared linalg_func tests use `eig_standard_supported()` = `cusolver_wrap::geev_available()` on CUDA/HIP (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:96-98`; HIP `:95-97`).

---

## 6. Numerical conventions and result semantics

### 6.1 Dtypes

- `eig`: `Out = EigResult<Tensor<Complex<T::Real>, Device, D::SmallerOne>, Option<Tensor<Complex<T::Real>, Device, D>>, Option<Tensor<Complex<T::Real>, Device, D>>>` for standard; homogeneous replaces the spectrum tensor's dim with `D`; generalized uses `DA::SmallerOne`/`DA` (`L2/blas_impl/eig.rs:89-93,120-124,285-289`; CUDA `:53-57,84-88,255-259,298-302`).
- `eigvals`: `Tensor<Complex<T::Real>, …, D::SmallerOne>` (or `D` with Homogeneous) (`L2/blas_impl/eigvals.rs:67,89,127,163`; CUDA `:46,71,116,154`).
- Real inputs are never returned real: f32→c32, f64→c64, c32→c32, c64→c64. `T::Real` is the real component type (`Complex<T::Real>`); all three fields share the same dtype. Faer behaves identically (`L2/faer_impl/eig.rs:5-7,113-117`; `eigvals.rs:63`).
- Effective scalar set: CPU four (via `LapackDriverAPI` impls, e.g. `crates-device/rstsr-openblas/src/driver_impl/mod.rs:18-19`); CUDA/HIP four (`CUDA/driver_impl/cusolver/eig/xgeev.rs:55-66`); Faer accepts any `T: ComplexField` (tested f64/c64). `BlasFloat` also covers f16/bf16, but no `LapackDriverAPI<f16/bf16>` exists, so those fail at compile time.
- NumPy computes single-precision inputs in double/cdouble and casts down; RSTSR runs the f32/c32 path in single precision (SGEEV/CGEEV, Xgeev f32/c32, faer f32/c32). Source-derived from `~/Git-Others/numpy/numpy/linalg/_linalg.py:201-222` and RSTSR's dtype paths; no numerical cross-comparison was run.

### 6.2 Eigenvalue ordering

- RSTSR does not sort. CPU BLAS: `?GEEV`/`?GGEV` output order; LAPACK does not sort (the Schur/QZ order; for real input, complex-conjugate pairs are consecutive with positive imaginary part first: `~/Git-Others/lapack/SRC/dgeev.f:95-100`). CUDA/HIP: vendor `Xgeev` order; CuPy also documents no order guarantee and warns it can differ from NumPy (`~/Git-Others/cupy/cupy/linalg/_eigenvalue.py:293-295`). Faer: its EVD/Schur order, which tests explicitly say differs from NumPy's (`L2/tests/test_faer_func/func_f64.rs:101-108`), so tests sort lexicographically before fingerprinting.
- Consequences for docs: never state a sorted spectrum; state that row/column pairing is between the spectrum and eigenvector columns; tests compare sorted spectra or per-slot sorted multisets (`SHARED/func_f64/eig.rs:240-247`; `eig.rs` `assert_same_spectrum`; `:256-285`).
- `eigvals` on CPU runs the same GEEV/GGEV routine with eigenvectors off; its eigenvalue order is the same LAPACK order (for exact same inputs/job flags). No separate ordering guarantee.

### 6.3 Left/right definitions and normalization

- Definitions:
  - right: `A v(j) = λ(j) v(j)` standard; `A v(j) = λ(j) B v(j)` generalized (`L2/blas_impl/eig.rs:1-3`; `SHARED/func_f64/eig.rs:154-180`; LAPACK `dgeev.f:43-47`, `dggev.f:49-53`).
  - left: `u(j)ᴴ A = λ(j) u(j)ᴴ`, equivalent to `Aᴴ u(j) = conj(λ(j)) u(j)`; generalized `Aᴴ u(j) = conj(λ(j)) Bᴴ u(j)` (`EigSide` doc `L2/traits_def.rs:284-285`; test `SHARED/func_f64/eig.rs:156-157,168-180`). `EigResult.left` stores `u` as columns; index `left[[i,j]]` = component i of eigenvector j.
- CPU standard normalization (GEEV): LAPACK normalizes both left and right eigenvectors to Euclidean norm 1 and makes the largest component real (`~/Git-Others/lapack/SRC/dgeev.f:49-50`, `:466`, `:497`; `zgeev.f:50-51`). RSTSR passes GEEV output through unchanged (`L2/ref_impl_blas.rs:169-188`). Tests: unit norm asserted on right columns (`SHARED/func_f64/eig.rs:267-285`); fingerprints of `|vl|`/`|vr|` implicitly encode unit norm for both (`:258-274`; test comment says "GEEV's unit-norm columns").
- CPU generalized normalization (GGEV + RSTSR): LAPACK GGEV scales each eigenvector so the largest component has `|re|+|im| = 1` (`~/Git-Others/lapack/SRC/dggev.f:149-150,170-171`; `zggev.f:138-139,156-157`). RSTSR then rescales **both** sides to unit 2-norm (`normalize_eigvec_columns`, `L2/ref_impl_blas.rs:190-210`, called at `:236-237`), matching SciPy's generalized code (`~/Git-Others/scipy/scipy/linalg/_decomp.py:290-294`). Tests: `SHARED/func_f64/eig.rs:256-258` (comment), `:288-317` (fingerprints and unit norm).
- Faer: faer's back-substitution fixes the pivot at `1` and does not normalize (`faer-0.24.4/src/linalg/evd/mod.rs` / `solvers.rs:1538-1625`; `L2/faer_impl/eig.rs:25-27`); RSTSR rescales each column to unit 2-norm (`normalize_columns`, `:28-44`, called at `:60`). No phase/real-largest-component canonicalization is applied. Zero-norm columns are not guarded (division by norm; source has no guard, `:33-41`); not reachable in tested fixtures.
- CUDA/HIP: no RSTSR normalization; real input is expanded from vendor pair-packed real VR; complex input is vendor VR (`CUDA/driver_impl/cusolver/eig/xgeev.rs:1-21`; `CUDA/linalg/lapack_eig/geev.rs:1-11`). Shared tests still assert unit norm / normalized fingerprints on standard fixtures (`SHARED/func_f64/eig.rs:259-285`; CUDA entry rotation norm `ENTRY/test_linalg_eig.rs:59-63`), so the normalized behavior is empirically expected of the vendor path on tested hardware; however, the CUDA/HIP development docs make **no** normalization or largest-component-real guarantee (`CUDA/linalg/doc.md:662-700`; `CUDA/linalg/hip-doc.md:10-18`). For user docs, scope the explicit LAPACK phase/norm contract to the CPU BLAS devices; for CUDA/HIP, say vendor `Xgeev` output (unit norm observed by shared tests, no phase guarantee); for Faer, unit 2-norm with arbitrary phase.
- Non-uniqueness: sign (real), phase e^{jφ} (complex), and basis in a repeated eigenspace are backend choices; do not promise elementwise agreement across devices/drivers or with NumPy/SciPy. Rescaled generalized vectors preserve phase from GGEV and are not canonicalized; LAPACK largest-component-real applies to standard only.
- `EigSide::Left` on CPU standard returns GEEV's left vectors, which **are** unit norm even though SciPy's docstring says "The left eigenvector is not normalized" (`~/Git-Others/scipy/scipy/linalg/_decomp.py:127`); SciPy's own standard left output comes from the same LAPACK routine, and its generalized code normalizes both (`:290-294`). RSTSR docs should state unit norm (standard and generalized) as the implemented behavior; if mentioning SciPy, avoid repeating the "not normalized" wording as RSTSR behavior.

### 6.4 Generalized and homogeneous semantics

- Non-homogeneous generalized: RSTSR returns `λ = α/β` computed by `write_generalized_eigenvalues` (`L2/ref_impl_blas.rs:267-299`) using `cdiv` (`:249-265`, Smith's algorithm for complex divisors, component-wise for real β):
  - β ≠ 0 → `α/β` (overflow/underflow-safe; tested at scales `1e160` and `1e-200` in `SHARED/func_f64/eigvals.rs:184-211`);
  - β = 0, α ≠ 0 → `inf + 0i` (`L2/ref_impl_blas.rs:290-291`);
  - β = 0, α = 0 → `NaN`: `nan + 0i` when **every** alpha in that slice is real, else `nan + nanj` (`:283`, `:292-296`).
  - The all-real decision is **per matrix slice**; SciPy makes it over the whole stacked array (`np.all(alpha.imag == 0)`, `~/Git-Others/scipy/scipy/linalg/_decomp.py:55-58`), so a stack mixing a complex-alpha slice with an all-zero slice can differ in the imaginary part of the NaN. Test only covers the real 3×3 pencil case: `inf+0j` and `nan+0j` (`SHARED/func_f64/eig.rs:531-554`); the `nan+nanj` branch and per-slice mixing are untested.
- Homogeneous form (standard or generalized): spectrum is the raw `(alpha, beta)` pair, **never divided** (`L2/ref_impl_blas.rs:461-478`):
  - RowMajor: `w[..., 0, j] = alpha(j)`, `w[..., 1, j] = beta(j)`; ColMajor: `w[0, j, ...] = alpha(j)`, `w[1, j, ...] = beta(j)` (`write_spectrum_row`, `:301-317`; test indexing `SHARED/func_f64/eig.rs:588-600`).
  - Standard problem: alpha = eigenvalues from GEEV, beta = exactly `Complex::one()` (`L2/ref_impl_blas.rs:472-476`; CUDA `CUDA/linalg/ref_impl_blas.rs:244-253` writes `ones_f`; tested exactly `beta == 1+0i` in `SHARED/func_f64/eig.rs:600` and `ENTRY/test_linalg_eig.rs:65-68` for `eigvals`).
  - Generalized: alpha/beta are GGEV's raw output; a singular pencil gives beta=0 without generating inf/nan (`L2/traits_def.rs:340-342`; tests: `SHARED/func_f64/eig.rs:531-554`, extreme scale `eigvals.rs:204-210`).
  - `eig((a, Homogeneous))` still computes right eigenvectors by default; `eigvals((a, Homogeneous))` computes none. Their alphas are compared with `allclose` in `SHARED/func_f64/eig.rs:497-511`, not bitwise; CUDA test checks `eigvals(a) == eig(a).eigenvalues` exact for the rotation only (`ENTRY/test_linalg_eig.rs:69-70`).
- Generalized with singular B on CPU: GGEV returns beta zero; `eigvals` maps via the rules above; `eig` homogeneous exposes the raw pair; `eig` non-homogeneous maps. No panic for singular pencils on CPU (except LAPACK `info` failures). CUDA/HIP generalized never reaches this code (refused).
- Left/right scaling relation: homogeneous form uses `(alpha, beta)` where `λ = α/β`; SciPy documents `w[1,i] * a @ vr[:,i] = w[0,i] * b @ vr[:,i]`, consistent with alpha row 0 / beta row 1 (`~/Git-Others/scipy/scipy/linalg/_decomp.py:106-119`).

### 6.5 Non-finite inputs

- RSTSR `eig`/`eigvals` perform **no finite check** on CPU/CUDA/HIP (no `_assert_finite` equivalent; `ref_impl_eig_nd_f` has no finite validation; `xgeev` driver header explicitly says so, `CUDA/driver_impl/cusolver/eig/xgeev.rs:11-15`). CPU LAPACK behavior on nonfinite is vendor-LAPACK-specific (may fail with `info > 0` or propagate); not tested in shared eig tests.
- Faer rejects nonfinite inputs before EVD (`faer-0.24.4/src/linalg/evd/mod.rs:1016-1021`) and maps to `FaerError` (`L2/faer_impl/eig.rs:54`, `eigvals.rs:22`).
- CUDA/HIP: measured CUDA Xgeev returns normally with `info=0` for 145 real and 58 complex nonfinite cases (sizes 2–4), so RSTSR does not attach a poison/raise guarantee to nonfinite inputs (`ENTRY/test_linalg_eig.rs:3-14`; `CUDA/linalg/doc.md:675-688`); no HIP measurement for eig (`crates-device/rstsr-hip/support.md:766-768` says the CUDA nonfinite measurements are not a HIP claim).
- NumPy/SciPy, in contrast, reject nonfinite by default (`~/Git-Others/numpy/numpy/linalg/_linalg.py:1498-1499,260-263`; `~/Git-Others/scipy/scipy/linalg/_decomp.py:214,236` via `check_finite=True`). This is a caller-visible difference to document.

### 6.6 `eig` vs `eigvals` code paths and rounding

- CPU BLAS: **same** walker `ref_impl_eig_nd_f`; `eigvals` calls it with `EigSide::None` (`L2/blas_impl/eigvals.rs:46`), so GEEV/GGEV run with `jobvl='N'`, `jobvr='N'`; `eig` default runs `jobvr='V'` (and `jobvl` per side) (`BT/lapack_eig/geev.rs:89-103`; `ggev.rs:114-131`). Eigenvalues come from the same QR/QZ phase; only eigenvector back-substitution is skipped. No separate algorithm or rounding contract; tests compare `eigvals` to `eig` outputs with `assert_same_spectrum_within(..., 1e-12)` (`SHARED/func_f64/eigvals.rs:49-76`), not exact equality.
- CUDA/HIP: same shared `ref_impl_eig_nd_f` with `EigSide::None`; GEEV builder gets `jobvr='N'` vs `'V'` (`CUDA/linalg/ref_impl_blas.rs:195-266`; `CUDA/linalg/lapack_eig/geev.rs:97-113`); entry test asserts exact equality of `eigvals` and `eig` spectrum for the rotation fixture (`ENTRY/test_linalg_eig.rs:69-70`). Both are standard-only.
- Faer: `eig` calls `a.into_faer().eigen()` (computes eigenvectors); `eigvals` calls `.eigenvalues()` (no eigenvectors) (`L2/faer_impl/eig.rs:54`; `eigvals.rs:22`); both run the EVD eigenvalue path. Tests fingerprint each separately; no cross-test equality between `eig` and `eigvals` on Faer.
- Homogeneous forms: `eig` with default Right still computes eigenvectors while `eigvals` does not; alpha/beta equality is only `allclose`-tested (CPU) and exact-tested for CUDA rotation. Do not claim bitwise equality across `eig`/`eigvals` in general.

---

## 7. Ownership, scratch, in-place, aliasing

### 7.1 Contract stated in source

- `L2/blas_impl/eig.rs:35-39`: "The inputs are consumed as scratch: an in-order owned or mutable input may be overwritten by the per-slice driver call when its batch needs no broadcast (`GEEV`/`GGEV` overwrite it on CPU and cuSOLVER; hipSOLVER may leave it intact; nothing is written back); every other input is copied into the call order. Treat every input as destroyed."
- `L2/ref_impl_blas.rs:378-382`: same statement (in-order owned/mutable destroyed when batch needs no broadcast; every other input copied; nothing written back). `L2/blas_impl/eigvals.rs:16-18`: "drivers run with both eigenvector flags off"; inputs consumed as scratch, exact rule in `eig`; "treat every input as destroyed."
- Faer: pure read; owned `Tensor` is consumed but not modified; no mutable form (`L2/faer_impl/eig.rs:1-16,101-123`).

### 7.2 Actual mechanics on CPU BLAS and CUDA/HIP

- The shared walker (CPU `L2/ref_impl_blas.rs:404-431`; CUDA `CUDA/linalg/ref_impl_blas.rs:216-225`) converts each input once with `overwritable_convert_with_order(input, order)` where `order = device.default_order()` (CPU `:401`; CUDA `:207`).
- `overwritable_convert_with_order` (`rstsr-core/src/tensor/tensor_mutable.rs:227-248`):
  - `is_ref()` → `TensorMutable::Owned(overwritable_copy(view, order))`: fresh buffer, caller tensor untouched.
  - non-ref (mutable view) and already in-order (`(order == ColMajor && f_prefer) || (order == RowMajor && c_prefer)`) → `TensorMutable::Mut(a)`: the caller's buffer is the driver's operand.
  - non-ref and off-order → `TensorMutable::ToBeCloned(a, work_buffer)`; `view_mut()` points at the work buffer (`tensor_mutable.rs:57-64`); only `clone_to_mut()` writes it back (`:88-96`).
- **No eig/eigvals walker calls `clone_to_mut`.** Grep over `L2/ref_impl_blas.rs`, `CUDA/linalg/ref_impl_blas.rs`, `L2/blas_impl/{eig,eigvals}.rs`, `CUDA/linalg/func_impl/{eig,eigvals}.rs` finds no `clone_to_mut` in the eig regions (other families, e.g. `eigh` at CUDA `ref_impl_blas.rs:301,331`, do use it). Therefore an off-order mutable view is left untouched (its pre-call contents remain) and only the fresh result is returned. This holds on CPU, CUDA and HIP.
- **Owned `Tensor` is physically copied.** Every impl's owned row uses `a.to_dyn().into()` (e.g. `L2/blas_impl/eig.rs:79,110,143,162,181,200,...`; `eigvals.rs:57,79`; CUDA `func_impl/eig.rs:43,74,...`). `to_dyn(&self)` returns `TensorView` (`rstsr-core/src/tensor/manipulation/into_dim.rs:154-242`), and `TensorReference` only has `From<TensorView>`/`From<TensorViewMut>` (`rstsr-core/src/tensorbase.rs:268-293`), so `is_ref()` is true and `overwritable_convert_with_order` copies into `TensorMutable::Owned`. The owner is consumed by value and dropped; it is never written. The public contract "treat as destroyed" is still prudent, but docs should not claim the owned allocation is literally overwritten by the driver.
- **Read-only inputs** (`&TensorAny`, `TensorView`) are copied into a device-order work buffer (fresh `Owned`); caller tensor untouched. On CPU with a strided input, the copy makes it contiguous in the call order; on CUDA likewise.
- **In-order mutable views** (`a.view_mut()`): the driver receives the caller's buffer directly:
  - CPU GEEV/GGEV overwrites it (LAPACK `?geev`/`?ggev` destroy `A`/`B`); shared tests assert `!allclose(a, snapshot)` when `eig_mutable_input_destroyed()` is true (`SHARED/func_f64/eig.rs:464-470`, `:474-483`, `:612-619`; `eigvals.rs:102-108`, `:162-169`).
  - CUDA cuSOLVER overwrites it (`eig_mutable_input_destroyed() → true`; entry test checks pointer identity, shared tests assert contents change).
  - HIP hipSOLVER leaves it intact (`eig_mutable_input_destroyed() → false`; `crates-device/rstsr-hip/support.md:766-770`; `CUDA/linalg/hip-doc.md:16-18`), so shared tests skip the destroyed-content assertion, but callers must still treat it as scratch and no results are written back.
- **Broadcast generalized case**: `a_in_place = a_stack.batch_shape() == batch_out`; `b_in_place = b_stack... == batch_out` (`L2/ref_impl_blas.rs:488-492`). If an input's batch must be broadcast, its per-output slices are copied out of a broadcast view into per-slice `Owned` tensors (`:498-518`); those copies are passed as mutable operands and may be overwritten, but the caller's input is not. Tests: `SHARED/func_f64/eig.rs:689-709` — with `a` batch `(2,3)` and broadcast `b` batch `(last axis 3 or first axis 2)`, `a` mutable is destroyed and `b` mutable is unchanged (and vice versa when both batches equal: both destroyed).
- **Per-slice driver behavior**: the walker passes each slice as `TensorReference::Mut` when in place; GEEV/GGEV/CUDA builders then call `overwritable_convert_with_order` again. For an in-place slice (already in order) this yields `Mut` and the driver writes into the converted input; for a slice copied into a fresh `Owned` buffer, the second conversion sees an in-order mutable view of that buffer and writes it (buffer discarded). No extra copy of in-place slices.
- **Outputs never alias inputs**: `eig_outputs` allocates fresh `zeros_f` spectrum and vector blocks (`L2/ref_impl_blas.rs:319-346`, `:438`); the walker writes into them; `assign_f` copies driver outputs. CUDA allocates fresh `zeros_f` (`CUDA/linalg/ref_impl_blas.rs:230-236`); Faer allocates fresh `zeros_f` and copies via `assign_f` (`L2/faer_impl/eig.rs:78-96`; `eigvals.rs:38-47`). The `eig` return fields are moved out of the result, not borrowed from the input; no `&` forms are returned.
- **In-place result write-back**: no in-place result variant exists for eig/eigvals (unlike `eigh`/`cho_factor`); the only in-place effect is destruction of an in-order mutable input. Off-order mutable inputs are not written back; result fields are fresh.
- **Faer**: `a.view().to_dyn()` into `faer_impl_eig_f`; each slice is converted to `MatRef` zero-copy (`rstsr-core/src/device_faer/conversion.rs:10-27`) and faer only reads through it; no copy on input, no write; owned `Tensor` is moved in and dropped after borrowing; no `TensorMut` impl means `eig(a.view_mut())` does not compile on `DeviceFaer` (source-derived; no compile test run).

### 7.3 Summary table for docs

| Input form | CPU BLAS | CUDA | HIP | Faer |
|---|---|---|---|---|
| `&TensorAny` / `TensorView` (read-only) | copied; untouched | copied; untouched | copied; untouched | borrowed zero-copy; untouched |
| `Tensor` (owned) | consumed; currently copied; caller buffer not physically overwritten | same | same | consumed; read-only; untouched |
| `TensorMut` in-order | driver overwrites caller buffer (audit: both `a`/`b` unless broadcast) | cuSOLVER overwrites | hipSOLVER leaves intact (still scratch) | ❌ compile |
| `TensorMut` off-order | work buffer; **not written back**; caller untouched | same | same | ❌ compile |
| result fields | fresh, no alias | fresh, no alias | fresh, no alias | fresh, no alias |
| generalized broadcast input (`a` or `b` with smaller batch) | copied per slice; caller untouched even if mutable | N/A (refused) | N/A (refused) | N/A |

- Docs should say: read-only inputs are never modified; in-order mutable inputs may be overwritten on CPU/CUDA (cuSOLVER) while hipSOLVER leaves them intact, but all mutable/owned inputs must be treated as consumed; off-order mutable inputs are copied and never written back; owned inputs are not written back in the current implementation (the public contract can still call them scratch); no result shares storage with an input.

---

## 8. Errors, panics, and the info/poison contract

All errors are `rstsr_core`/`rstsr_common` `Error` values (`RSTSRError` inner). The panic anchor calls `rstsr_unwrap`, which panics with `"RSTSR Error: {:?}"` of the inner error (plus a backtrace banner when `backtrace` is on); `Error`'s `Display` is `Debug`, so `err.to_string()` contains the variant name (e.g. `InvalidLayout`) (`rstsr-common/src/error.rs:88-99,110-125`). Tests rely on this (`SHARED/func_f64/eig.rs:640,734`).

### 8.1 Side strings

- `EigSide::try_from(&str)`/`FromStr`: `"...": Err(InvalidValue, "invalid eig side '{s}'")` (`L2/traits_def.rs:305-316`). This runs in the `&str` wrappers before any device/walker check; on CUDA/HIP `eig((a, "diagonal"))` therefore gives `InvalidValue`, not `UnImplemented` (test only checks a panic for `"diagonal"` at `SHARED/func_f64/eig.rs:485-489`; message not asserted). Faer has no `&str` impl (compile error).
- Side strings are case-sensitive; `"None"`, `"Left"` etc. are invalid.

### 8.2 Layout/shape/device errors (CPU BLAS, CUDA/HIP standard; Faer where applicable)

| Condition | Kind | Exact message | Source |
|---|---|---|---|
| fewer than 2 dims (a or b) | `InvalidLayout` | `linalg: expected at least 2 dimensions, got {ndim}` | `L2/stack.rs:20-25`; Faer `L2/faer_impl/batch.rs:40`; CUDA via same `StackLayout` `CUDA/linalg/ref_impl_blas.rs:223` |
| `a` matrix axes not square | `InvalidLayout` | `{entry}: matrix a must be square, got {m}x{n}` (CPU/CUDA/HIP) | `L2/ref_impl_blas.rs:407-414`; `CUDA/linalg/ref_impl_blas.rs:217-225` |
| `a` not square on Faer | `InvalidLayout` | `eig: the matrix must be square, got {m}x{n}` / `eigvals: the matrix must be square, got {m}x{n}` | `L2/faer_impl/eig.rs:73-74`; `eigvals.rs:34-35` |
| `b` matrix shape differs from `a` | `InvalidLayout` | `{entry}: a and b must share the matrix shape, got {:?} vs {:?}` | `L2/ref_impl_blas.rs:420-427` |
| `a` and `b` batch shapes do not broadcast | `InvalidLayout` | `Broadcasting failed.` | `rstsr-common/src/layout/broadcast.rs:69` via `L2/ref_impl_blas.rs:433-436` |
| `a`/`b` on different devices (generalized CPU) | `DeviceMismatch` | `{entry}: a and b are on different devices` | `L2/ref_impl_blas.rs:415-418` |
| static `a`, `b.ndim() > a.ndim()` (CPU only) | `InvalidLayout` | `{entry}: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is {ndim_a}-D, b is {ndim_b}-D); use dynamic dims` | `L2/ref_impl_blas.rs:348-363`, called `L2/blas_impl/eig.rs:293` (+ homogeneous generalized), `eigvals.rs:131,167` |
| direct builder shape checks (users of `BT/lapack_eig`/CUDA builder) | `InvalidLayout` | `Lapack GEEV: A must be square, got {n} x {m}`; `Lapack GGEV: A must be square, got {n} x {m}`; `Lapack GGEV: B must be {n} x {n}`; CUDA `Lapack GEEV: A must be square, got {n} x {m}` | `BT/lapack_eig/geev.rs:62-63`; `ggev.rs:81-82`; `CUDA/linalg/lapack_eig/geev.rs:87` |

Order of checks (important for docs and test expectations):
- CPU/CUDA/HIP standard walker: convert `a` → split stack/ndim check → square check `a` → allocate output → empty shortcut → per-slice driver.
- CPU generalized walker: same for `a`, then convert `b` → `StackLayout` ndim check on `b` → `b` matrix-shape check → broadcast → allocate → empty shortcut → per-slice driver. Device mismatch is checked before `b` conversion but after `a`'s square check (`L2/ref_impl_blas.rs:404-431`). Static-rank check runs before all of this in static generalized impls.
- CUDA/HIP walker: **UnImplemented check first** (`b.is_none()` and side not Left/Both), then convert `a`, ndim, square, allocate, empty.
- Faer: `batch_and_matrix_shape` (ndim) → square → empty shortcut → faer call.
- Static generalized CPU rank mismatch with `a` static and `b` non-square/1-D: rank error fires before `b` shape checks (because the check is at impl entry); e.g. `eig_f((a: Ix2, b: Ix3))` yields "more batch axes" regardless of b's contents.

### 8.3 Unsupported-form refusals (CUDA/HIP)

- Entry-level walker: `rstsr_assert!(b.is_none() && !matches!(side, EigSide::Left | EigSide::Both), UnImplemented, "{entry}: generalized and left/both-sided problems are not implemented on {}", crate::backend::BACKEND)` (`CUDA/linalg/ref_impl_blas.rs:210-215`). `BACKEND` is `"CUDA"` or `"HIP"` (`CUDA/backend.rs:9,64`). So exact messages:
  - `eig: generalized and left/both-sided problems are not implemented on CUDA` (or `HIP`), for `eig` with `b` or Left/Both, including empty inputs and regardless of `EigSide::Left` through string/flag (valid strings/flags map to enum before this).
  - `eigvals: generalized and left/both-sided problems are not implemented on CUDA` for `eigvals` with `b`; `eigvals` never passes Left/Both, so `(a,b)`/`(a,b,Homogeneous)` are the triggers.
  - `eig((a, "none"))`, `eig((a, EigSide::Right))`, `eig((a, Homogeneous))`, `eig((a, EigSide::None, Homogeneous))`, `eigvals((a, Homogeneous))` all pass.
- Direct CUDA GEEV builder refuses `left` with `UnImplemented "eig: left and both-sided eigenvectors are not implemented on {BACKEND}"` (`CUDA/linalg/lapack_eig/geev.rs:76-82`); not normally reachable through the linalg entries because the walker refuses earlier.
- Xgeev route absence:
  - `driver_geev` first checks `geev_available()`; if false: `UnImplemented "{SOLVER_LOWER}: the generic Xgeev route requires {GEEV_REQUIREMENT}"` (`CUDA/driver_impl/cusolver/eig/xgeev.rs:355-360`), i.e. CUDA `"cusolver: the generic Xgeev route requires CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer"`, HIP `"hipsolver: the generic Xgeev route requires hipSOLVER generic Xgeev support"` (`CUDA/cusolver_wrap/x_symbol.rs:256-258`).
  - Symbol resolution failure: `UnImplemented "{SOLVER_LOWER}: this {SOLVER} library does not export `{name}` ({required} is required)"` (`x_symbol.rs:646-655`), e.g. CUDA `"cusolver: this cuSOLVER library does not export `cusolverDnXgeev` (CUDA 12.6 Update 2 (cuSOLVER 11.7) or newer is required)"`; HIP `"hipsolver: this hipSOLVER library does not export `hipsolverDnXgeev` (hipSOLVER generic Xgeev support is required)"`.
  - No cuSOLVER handle: `UnImplemented "cusolver: cuSOLVER is not available on this device"` / `"hipsolver: hipSOLVER is not available on this device"` (`CUDA/backend.rs:80,25`; `xgeev.rs:317-320`).
  - Forced legacy gate: `UnImplemented "{SOLVER}: `{ENV_PREFIX}_GATE=legacy` selects the legacy route, so the generic entry is not used"` (`x_symbol.rs:608-617`); not the default.
  - `dynamic-linking`: CUDA links Xgeev only under CUDA 12.8+ cudarc pin (`CUDA/linalg/doc.md:49-54`); HIP dynamic-linking cannot link it and refuses standard eig/eigvals (`crates-device/rstsr-hip/support.md:757-765`).
  - Availability is runtime-probed on default builds; a library with the symbol works regardless of toolkit version used to compile (`x_symbol.rs:300-313`). HIP probes `hipsolverDnXgeev` (`x_symbol.rs:305-313,668-677`).
- On CUDA/HIP, a non-square `a` with `Left`/`Both` returns `UnImplemented` (refusal first), not `InvalidLayout`; conversely a standard non-square `a` returns `InvalidLayout` (`CUDA/linalg/ref_impl_blas.rs:210-225`). `ENTRY/test_linalg_eig.rs:72-80` checks UnImplemented for `eig_f((empty, Left))`, `eigvals_f((empty, empty))`, `eig_f((a, Left))`.

### 8.4 CPU LAPACK `info` errors

- Both GEEV/GGEV builders call `map_lapack_info(info, "Lapack GEEV" | "Lapack GGEV")?` (`BT/lapack_eig/geev.rs:104`; `ggev.rs:131`; CUDA uses `InfoSlot` instead).
- `BT/util/util_error.rs:15-33`:
  - `info == 0` → `Ok(())`;
  - `info == -1010 || -1011` (allocation sentinel) → `MemoryError "{routine}: workspace allocation failed"`;
  - `info < 0` → `InvalidValue "{routine}: illegal argument in argument {neg} (internal bug, please report)"`;
  - `info > 0` → `InvalidValue "{routine} (info = {info})"`.
  - So CPU failures read `"Lapack GEEV (info = 1)"`, `"Lapack GGEV (info = 2)"` etc.; these are returned from `eig_f`/`eigvals_f` and panic via the anchor as `RSTSR Error: InvalidValue(...)` (Debug).
- LAPACK semantics behind `info > 0`: GEEV: QR failed to compute all eigenvalues, no eigenvectors computed, converged tail in `WR/WI` (`~/Git-Others/lapack/SRC/dgeev.f:167-173`); GGEV: 1..N QZ iteration failed, no eigenvectors computed but alpha/beta correct for j>INFO, N+1 DHGEQZ error, N+2 DTGEVC error (`~/Git-Others/lapack/SRC/dggev.f:198-211`). RSTSR **discards** partial results and returns the error; it never returns partial spectra/eigenvectors. First failing slice aborts the loop (error propagates via `?`), so later slices are not run.
- CPU non-convergence is not tested end-to-end in shared eig tests; the mapping is shared with all LAPACK routines (`BT/util/util_error.rs`).

### 8.5 CUDA/HIP `info` / poison / `linalg_check_info`

- CUDA GEEV builder: `InfoSlot::new_f(device.stream(), "Lapack GEEV", InfoRule::AnyNonzero)` (`CUDA/linalg/lapack_eig/geev.rs:88`); `InfoRule::AnyNonzero` = every nonzero info is a failure (`CUDA/linalg/info.rs:12-30`).
- Default (`linalg_check_info=false`, default in `CUDA/flags.rs:56-59,77,93`): `InfoSlot::report` allocates/uses the stream poison slot lazily (`CUDA/stream.rs:123-124`) and calls `poison_and_mark` (`CUDA/linalg/info.rs:94-103`): one kernel NaN-fills the failed output view and atomically records the first failure `(routine, slice, info)` in the stream's poison slot (`CUDA/kernels/poison.rs:23-35`; slot format `{poisoned, routine, slice, info}` `CUDA/linalg/poison.rs:1-4,68-114`). No host sync is added. Query `poisoned(&device)`/`poisoned_f(&device)` returns `LinalgPoison { routine: &'static str, slice: usize, info: i32 }` and clears the slot; it is per ordinal/stream and first-failure-wins (`CUDA/linalg/poison.rs:96-137`).
- With `linalg_check_info=true`: `report` does one D2H read of the info slot; on failure it raises `InvalidValue "{backend} linalg: {routine} failed at slice {slice} (info = {v})"` where `backend` is `"cuda"`/`"hip"`, `routine` is `"Lapack GEEV"`, and `slice` is the stack index (0 for a lone matrix) (`CUDA/linalg/info.rs:78-92`; `backend` = `BACKEND_LOWER` `CUDA/backend.rs:10,65`; `slice_index` from `with_slice_index` `CUDA/linalg/poison.rs:47-62`).
- Which outputs are poisoned/checked for `eig`:
  - Standard non-homogeneous: walker reports `info` on the written spectrum slice `w` and on the eigenvector slice `vr` (`CUDA/linalg/ref_impl_blas.rs:247-262`). Under default policy both are NaN-filled on failure; under check_info the error is raised at the `w` report (first), before the `vr` report.
  - Homogeneous standard: `beta` is written as `ones_f` before reporting; the `w` slice is `2×n` in call order, so a failure NaN-fills both the alpha and beta rows for that slice; under check_info the error is raised before return (`CUDA/linalg/ref_impl_blas.rs:244-257`). Empty slices never report (empty shortcut at `:236-238`).
  - `eigvals`: same walker with `right=false` → only the `w` slice is reported (`CUDA/linalg/ref_impl_blas.rs:247-262`).
  - Real-input GEEV path: pair expansion kernel is guarded by `info` (`CUDA/linalg/lapack_eig/geev.rs:1-11`; `CUDA/kernels/eig.rs` `postprocess`), so on failure expansion writes nothing; the NaN fill + record comes from the report. Complex input writes W/VR directly from the vendor.
  - The GEEV builder's direct `internal_run` also reports `w` and `vr` (`CUDA/linalg/lapack_eig/geev.rs:119-127`), so direct builder users get the same contract.
- End-to-end caveat: on the probed CUDA 13.4 runtime (RTX 5070 Laptop GPU, cuSOLVER 12.3.4), 145 real f64 + 58 complex c64 nonfinite cases all returned `info=0`; no reliable `info > 0` Xgeev case was found. Hence poison/raise is tested at kernel/report level (pair-expansion `info` guard and `InfoSlot::report`), not through a failing Xgeev call (`ENTRY/test_linalg_eig.rs:3-14`; `CUDA/linalg/doc.md:675-688`). HIP nonfinite/pain behavior for eig is not measured; support statement says CUDA measurements are not a HIP claim (`crates-device/rstsr-hip/support.md:766-768`).
- Test coverage for info/poison: `CUDA/linalg/info.rs` unit tests (rule semantics, report behavior) exist (`:110+`); the eig entry does not call `poisoned` or force a failure. There are `linalg_check_info` entry tests for other families (e.g. `ENTRY/test_linalg_entries.rs`), not for eig.

### 8.6 Faer errors

- EVD failure (including nonfinite input check in faer): `FaerError` `"Faer Eigen error: {e:?}"` in both `eig` and `eigvals` (`L2/faer_impl/eig.rs:54`; `eigvals.rs:22`). `EvdError::NoConvergence` is returned for any non-finite input element (`faer-0.24.4/src/linalg/evd/mod.rs:1016-1021`); other EVD errors map the same way.
- Shape/ndim: see §8.2.
- Faer `normalize_columns` divides by each column's 2-norm without a zero guard (`L2/faer_impl/eig.rs:33-41`); a zero column would yield NaN, but the source/faer pivot construction does not produce zero columns in tested cases; unverified.
- There is no in-place/off-order write-back error (read-only only); no `TensorMut` compile surface.

### 8.7 Panic anchor behavior

- `eig`/`eigvals` are the panic anchors; `eig_f`/`eigvals_f` return `Result`. The anchor panics on the errors above with `"RSTSR Error: {:?}"` (`rstsr-common/src/error.rs:110-125`). Tests use `catch_unwind` or `should_panic` on `eig`/`eigvals` for:
  - `EigResult` conversion panics (§2.1);
  - unsupported Left/Both on CUDA/HIP: `SHARED/func_f64/eig.rs:413-416,429-432` catches panic of `eig((a, EigSide::Left))`/`Both` and `eig((a, …, EigSide::Left, Homogeneous))`; note the shared test does not test string/flag left panics on unsupported devices;
  - unknown side string: `SHARED/func_f64/eig.rs:485-489` panics for `"diagonal"`;
  - non-square: `eig_f` returns error in tests, anchor panic equivalent);
  - Faer non-square/ndim not tested.
- Since `Error` Display is Debug, `to_string()` assertions usually check `"InvalidLayout"` (e.g. `SHARED/func_f64/eig.rs:640,734`); exact message text is not asserted except conversion panics and the `EigSide` parse tests (none for the message string in shared tests).

---

## 9. Tests: inventory, coverage, gaps

### 9.1 Shared conformance suite (`SHARED/func_f64/{eig,eigvals}.rs`, c64 twins)

- These files are symlinked into each of the six CPU device crates (`crates-device/rstsr-openblas/tests/linalg_func/func_f64/eig.rs` etc.) and into CUDA/HIP (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/eig.rs`, HIP symlink to CUDA; c64 likewise). They run on all eight BLAS/Xgeev devices (subject to predicates).
- `SHARED/func_f64/eig.rs` (881 lines; c64 892 lines, same structure; numbers below f64):
  - Helpers `7-256`: spectrum sorting/canonical order; `assert_slot_relation` `154-183` (right/left residuals, generalized residual with B; left uses `conj(w)` and `Aᴴ`/`Bᴴ`; tolerance `1e-10 * scale`); `assert_parity` `209-254` (batch slots vs 2-D calls; sorted spectrum multiset and order-invariant `|v|` fingerprints); `small_operands` (4×4), fingerprints, unit-norm checks.
  - `test_eig` `:258-286`: 128×128 leading block of manifest `a`; SciPy fingerprints of sorted spectrum, sorted `|vl|`, sorted `|vr|`; unit 2-norm on right vectors columns 0,1,63,127; side Both on devices with left support else Right. This is the main CPU/CUDA/HIP standard test.
  - `test_eig_generalized` `:288-318` (approx): 256×256 pencil with SPD `b`; SciPy fingerprints; both sides; unit norms.
  - `test_eig_overloads` `:378-490`: all 16 forms across all 4 operand kinds for `a` (and `b` if generalized supported); side enum/strings/`FlagSide`; homogeneous forms; behavior of Left/Both on unsupported devices (panic caught); mutable inputs destroyed per predicate; unknown string panics. On CUDA/HIP generalized/left branches are skipped; `eig((a, b))` isn't called when generalized unsupported (the `default_call!` macro is only used in the forms invoked on supported paths; however `ga` is optional and `with_b_kinds` is behind `if eig_generalized_supported()` `:460-470`). Note: `assert_form` checks the returned `Option` fields and `left`/`right` presence.
  - `test_eig_homogeneous` `:494-511`: `eig((a, Homogeneous))` shape `[2,4]`, `eigvals((a, Homogeneous))` allclose; generalized branch if supported.
  - `test_eig_docstring` `:512-529`: 90° rotation `[[0,-1],[1,0]]`; eigenvalues ±i; right vectors unit norm with `v0` real (largest-component-real convention) and ratio; this is the legacy "docstring example" intended for the anchor.
  - `test_eigvals_generalized_degenerate` `:531-554`: singular pencil gives `inf+0j` when alpha≠0,beta=0 and `nan+0j` when both zero (only real-alpha/real-pencil case; no complex `nan+nanj` branch, no per-slice mixing).
  - `test_eig_nd` `:556-641`: both order modes, batch `[2,3]`, n=5; standard shapes/parity; Both if supported; homogeneous shape `(B...,2,n)` and alpha==eigvals, beta exactly `1+0i` (explicit RowMajor/ColMajor slicing); non-contiguous batch slice; in-order mutable destroyed per predicate; zero-size/empty batch shapes; non-square and dynamic 1-D errors (`InvalidLayout`).
  - `test_eig_nd_generalized` `:644-742`: broadcast `b` with one batch dim (RowMajor last axis vs ColMajor first axis); parity; homogeneous shape; a destroyed vs broadcast b untouched (`:689-709`); equal batch both scratch; mixed operand kinds and `"left"`/`"both"` strings; generalized empty shapes; shape-mismatch errors (wrong a size, non-square a/b, 1-D b).
  - `test_eig_result_conversions` `:744-761`; panic tests `:762-842` (messages); static-rank b test `:844-881` ("more batch axes" for four forms, dynamic broadcast works).
- `SHARED/func_f64/eigvals.rs` (211 lines; c64 211):
  - `test_eigvals` `:9-36`: standard 128×128 and generalized 256×256 fingerprints.
  - `test_eigvals_overloads` `:42-108`: all 16 operand combos for four forms; comparison to `eig(...).eigenvalues` / homogeneous within tolerance; generalized forms error when unsupported; mutable inputs destroyed per predicate; two-forms error branch for generalized-unsupported.
  - `test_eigvals_nd` `:110-182`: both orders, shapes, parity; generalized; homogeneous shapes; mutable destruction; zero-size and empty-batch shapes; non-square error.
  - `test_eigvals_generalized_extreme_scale` `:184-211`: `λ=α/β` for pencil scaled by 1e160 and 1e-200 (no overflow/underflow), homogeneous alpha/beta finite/nonzero.
- c64 variants: `func_c64/eig.rs` 892 lines, test functions at `:260,294,366,485,502,526,569,657,759-858` (same structure); `func_c64/eigvals.rs` 211 lines.
- Predicates: `BT/blas_tests_impl/linalg_func/mod.rs:153-177` returns all `true` on CPU; CUDA overrides left/generalized `false`, standard=`geev_available()`, mutable-destroyed `true` (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:86-103`; c64 `:88-105`); HIP left/generalized `false`, standard=`geev_available()`, mutable-destroyed `false` (`crates-device/rstsr-hip/tests/linalg_func/func_f64/mod.rs:87-104`; c64 `:82-99`).
- Parallel/threading notes for running these tests: every `crates-device/*` test must use `--test-threads=1` (local policy); `RSTSR_DEV=1` applies only to device crates. No tests were run in this scout.

### 9.2 CUDA/HIP entry and policy tests

- `ENTRY/test_linalg_eig.rs` (symlinked into `HIP/tests/entry_develop/test_linalg_eig.rs`; wired in `ENTRY/main.rs` and HIP `entry_develop/main.rs:87`):
  - header `:1-14`: nonfinite measurements, no host finite check/read-back, poison/raise tested at kernel/report level.
  - `check_dtype::<T>` `:29-84`: f32/f64/c32/c64, both orders, `linalg_check_info=true`; rotation ±i; unit norm and residual; `eigvals((a, Homogeneous))` shape `[2,2]` with beta exactly `1+0i`; `eigvals(a) == eig(a).eigenvalues` exact; empty 0×0 `eigvals` shape `[0]`; `eig_f((empty, Left))`, `eigvals_f((empty, empty))`, `eig_f((a, Left))` all `UnImplemented`.
  - `standard_eig_all_dtypes_both_orders` `:87-94` runs `check_dtype` for all four dtypes under `require_geev!()`.
  - `standard_eig_preserves_mutable_ownership_and_refuses_unsupported_forms` `:96-113`: mutable `a` buffer pointer unchanged; `(a,b)`, `(a,Both)`, `(a,b,Homogeneous)` all `UnImplemented`.
  - `standard_eig_allocation_witness` `:114-125` (`alloc_trace`): read-only and mutable `eig` keep 2 allocations alive (w+vr).
- `ENTRY/test_linalg_policy.rs:664-776`: GEEV compute policy: default and Pedantic solve ±i in all four dtypes; a sole `Reduced(Tf32)` rule (keyed by the input type, including f32/c32/f64/c64) exhausts the rule list naming `rule#0`/`Effective`; `[Reduced(Tf32), Pedantic]` rescues; a c32-keyed rule doesn't affect f32; `require_geev!()` on all. HIP runs the shared policy cells? `ENTRY` is CUDA; HIP's entry list does not include a policy test file (`ls HIP/tests/entry_develop` has no test_linalg_policy), and HIP hipSOLVER accepts Effective only (`support.md:725-736`); so policy coverage for eig is CUDA-specific.
- No CPU entry-level eig tests exist: `rg "linalg::eig" crates-device --include=*.rs` outside CUDA/HIP and `linalg_func` finds only CUDA `test_linalg_policy.rs`/`test_linalg_eig.rs`. CPU coverage is the shared `linalg_func` suite (f64/c64 only).

### 9.3 Faer tests

- `L2/tests/test_faer_func/func_f64.rs`:
  - `test_eig` `:95-129`: 1024×1024 f64; `rt::linalg::eig(a.view())`; destructures `(w, v)` via `.into()`; sorts eigenvalues lexicographically because "numpy's and faer's orders differ"; fingerprints sorted spectrum (`-36.380652131982586, -116.87071686473277`) and elementwise `|v|` in sorted order (`-12.000277853410061`); implicitly checks unit-norm scaling (fingerprints).
  - `test_eigvals` `:131-140`: same matrix; sorted spectrum fingerprint matches `test_eig`'s; no cross-check against `eig`.
- `L2/tests/test_faer_func/func_c64.rs`: `test_eig` `:88-122`, `test_eigvals` `:124-133`, analogous c64 fingerprints.
- No Faer tests for: stacks, empty inputs, non-square/ndim<2 errors, side/generalized/homogeneous (not implemented), `TensorMut` compile behavior, `FaerError`/nonfinite, or f32/c32. (Source and existing `test_faer_func` only cover the 2-D standard bare forms.)

### 9.4 What is not tested (documentation-relevant gaps)

- CPU `eig`/`eigvals` for f32/c32: the shared suite is f64/c64 only; CUDA/HIP entry tests cover f32/c32 standard. Do not cite CPU f32/c32 tests as existing.
- Faer: stacked `eig`/`eigvals`, empty, shape errors, nonfinite, f32/c32, output layout/contiguity; only 2-D standard f64/c64 are tested.
- Off-order mutable write-back: no eig/eigvals test checks that an off-order mutable view is *unchanged* (the code never writes back); inherited from other families' patterns, not covered here.
- Owned `Tensor` physical overwrite: not observable/tested; source shows copy.
- Invalid side string **error kind/message**: only a panic with `"diagonal"` is tested in shared overloads; `EigSide::try_from` parsing is tested only by the writer's temporary probe? (Tracked tests: no direct `TryFrom` test found; writer's untracked `tests/tmp_l2a.rs` exercises it, not evidence.)
- Device mismatch (`DeviceMismatch`) and broadcast-failure messages for eig: not directly tested; source-only.
- Static rank check on CUDA/HIP: not tested (generalized refusal preempts).
- CUDA/HIP Xgeev `info > 0`, poison path, and `linalg_check_info` raise for eig: not tested end-to-end (only kernel/report-level and documented); nonfinite CUDA measured but not in tracked test assertions; HIP nonfinite not measured.
- Homogeneous empty `eig`/`eigvals` on CUDA/HIP: untested; source-derived `(2,0)` row-major.
- `eig((a, Homogeneous))` for CUDA/HIP is covered via shared `test_eig_homogeneous` when hardware is present, but the entry test only checks `eigvals((a, Homogeneous))`.
- No doctests/doc_draft for eig/eigvals at HEAD; writer is creating them (untracked at snapshot).

---

## 10. Reference semantics and caller-visible differences

### 10.1 NumPy v2.5.2 (`~/Git-Others/numpy`, tag `v2.5.2`, `48fecee545`)

- API: `numpy.linalg.eig(a)` (`numpy/linalg/_linalg.py:1367`), `eigvals(a)` (`:1182`) — one positional matrix argument, no `b`, no left/both, no homogeneous. Batch axes are the last two (`(..., M, M)`), input must be square (`_assert_stacked_square`, `:250-258`), finite (`_assert_finite`, `:260-263`).
- Result: `eig` returns a namedtuple `EigResult(w, wrap(vt))` (`:1510`) with fields `eigenvalues`/`eigenvectors` (namedtuple defined in the module's result types); `eigvals` returns `w` only.
- Dtype: `eig` signature `'D->DD' if complex else 'd->DD'` (`:1504`), casts both outputs to `_complexType(result_t)` (`:1507-1508`); `eigvals` same (`:1260-1265`). So **always complex** even for real input with real spectrum, despite the stale docstring `:1381-1384` ("cast to a real type").
- Precision: `_commonType` computes in double/cdouble for f32/c32 inputs (`:201-222`); NumPy therefore upcasts single-precision inputs internally and casts results back to c64/c32? `result_t=single` → `_complexType(single)=csingle` (c32) for f32; f64→cdouble. RSTSR runs native f32/c32 solvers.
- Ordering: not necessarily ordered `:1382-1384`; eigenvalues repeated by multiplicity; eigenvectors unit 2-norm, column `j` for `w[j]` (`:1389-1393`).
- Errors: `LinAlgError` on non-convergence; nonfinite rejected by `_assert_finite`.
- RSTSR modeling: RSTSR CPU `eig` is a superset of NumPy's right-vector form plus SciPy features; every NumPy-valid standard call has an RSTSR analogue (`eig(a)` / `eigvals(a)`), with the differences listed in §10.6.

### 10.2 SciPy `dcd143708c` (`~/Git-Others/scipy`, `v0.17pre-24605-gdcd143708c`)

- Signatures: `eig(a, b=None, left=False, right=True, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False)` (`scipy/linalg/_decomp.py:72-73`); `eigvals(a, b=None, overwrite_a=False, overwrite_b=False, check_finite=True, homogeneous_eigvals=False)` (`:830-831`), which delegates to `eig(..., left=0, right=0, ...)` (`:926-928`).
- Left/right: flags; left definition `a.H @ vl[:,i] = w[i].conj()*b.H @ vl[:,i]` (`:75-80` doc); right `a @ vr[:,i] = w[i]*b @ vr[:,i]`. `left=False, right=True` default; returns `w` alone when neither; `(w, vl)`, `(w, vr)`, `(w, vl, vr)` otherwise (`:298-306`).
- Generalized: optional `b`; validates shapes and broadcasts batch dims (`:219-248`); `?GGEV`; rescales **both** `vl` and `vr` to unit 2-norm (`:290-294`). Standard vectors come from `?GEEV` (unit norm; SciPy's doc says left is "not normalized" `:127`, but the standard left vectors from LAPACK are unit norm).
- Homogeneous: `homogeneous_eigvals=True` returns `np.stack((alpha, beta), axis=-2)` (`_make_eigvals`, `:37-41`), shape `(..., 2, N)`, alpha at `[...,0,i]`, beta at `[...,1,i]`; SciPy docs state `w[1,i]*a@vr[:,i] = w[0,i]*b@vr[:,i]` (`:106-119`). Standard homogeneous beta = ones; generalized empty homogeneous gets `(batch,2,0)` by stacking.
- Non-homogeneous generalized: `nan`/`inf` rules in `_make_eigvals` (`:44-60`): β≠0 → α/β; β=0 & α≠0 → `np.inf`; β=0 & α=0 → `nan` if `np.all(alpha.imag == 0)` over the **whole stack**, else `complex(nan, nan)`.
- Empty inputs: early return with `batch_shape + (0,)`, `batch_shape + (0,0)` vectors, then `_make_eigvals` for homogeneous (`:256-270`); works before dtype upcast? "after potential upcasting of `a` due to `b`".
- Batch: `ndim > 2` interpreted as a batch of matrices (`:170`, `:908`); batch support for `eig` added in SciPy 1.16.0 (`~/Git-Others/scipy/doc/source/release/1.16.0-notes.rst:75-76,673`).
- Always complex dtype since SciPy 2.0.0: tests assert `complex128` for real input with real spectrum, both standard and generalized (`scipy/linalg/tests/test_decomp.py:205-226`), and for real input with complex spectrum (`:237-250`). So `L2/blas_impl/eig.rs:17-19`'s "SciPy casts ... to a real dtype" is stale.
- Finite checks: default `check_finite=True`; `_asarray_validated` rejects nonfinite (`:214,236`).
- Overwrite flags: hints; code only uses in-place for 2-D F-contiguous inputs (`:228-234`; generalization `:251-253`).
- Ordering: not sorted; LAPACK order.
- RSTSR modeling: CPU BLAS `eig`/`eigvals` explicitly follows SciPy's `eig` (`L2/blas_impl/eig.rs:17`; `eigvals.rs:12`) for `b`, left/right, homogeneous, empty shapes, batch semantics and GGEV normalization. The differences are §10.6.

### 10.3 Netlib LAPACK v3.12.1 (`~/Git-Others/lapack`, `6ec7f2bc4`)

- `dgeev.f`: purpose and definitions `:39-50`; `?GEEV` standard eigenvectors normalized to Euclidean norm 1 and largest component real (`:49-50`, `:466`, `:497`; `zgeev.f:50-51`); real-input WR/WI and conjugate pair order `:95-100`; INFO `:167-173` (INFO=i>0 QR failed, no eigenvectors, tail converged); A overwritten on exit (standard LAPACK behavior). JOBVL/JOBVR `'N'`/`'V'` (`:56-68`).
- `dggev.f`: purpose `:40-53`; alpha/beta representation (`:45-48`); left/right definitions (`:51-60`); each eigenvector scaled so largest component has `|re|+|im|=1` (`:149-150,170-171`; `zggev.f:138-139,156-157`); INFO `:202-211` (1..N QZ failure with alpha/beta tail valid; N+1 DHGEQZ; N+2 DTGEVC). Neither routine sorts.
- RSTSR CPU: standard `?GEEV` pass-through (`L2/ref_impl_blas.rs:169-188`); generalized `?GGEV` then RSTSR unit-norm rescale both sides (`:212-247`); info mapped (§8.4); real T assembles complex outputs from LAPACK's real slots (`BT/driver_impl/lapack/eig/geev.rs`, `ggev.rs`; `BT/util/util_eig.rs` `pack_eigenvalues`/`unpack_real_eigvecs`). Real-input conjugate pair ordering is therefore LAPACK's (positive imaginary first) on the CPU path; docs should not extend this to Faer/CUDA/HIP.
- LAPACK complex routines: `zgeev`/`zggev` follow the same conventions; complex input passes through without pair expansion.

### 10.4 Array API 2025.12 (`~/Git-Others/array-api`, `ff497ed8`)

- `eig(x, /) -> Tuple[array, array]` (`array_api_stubs/_2025_12/linalg.py:168-249`); added in 2025.12 (`:233`). Input `(..., M, M)` floating (`:212-216`); returns a namedtuple with fields `eigenvalues`/`eigenvectors` (`:218-223`); eigenvalues `(..., M)`, complex dtype same precision as `x` (`:221`); eigenvectors `(..., M, M)`, same dtype as eigenvalues (`:223`); "These matrices must be orthogonal" (`:223`) — mathematically only true for normal matrices; RSTSR does not claim orthogonality, and general matrices do not have orthogonal eigenvectors. Order unspecified (`:228`); warns eigenvectors non-unique and may differ between hardware/software (`:194-206`).
- `eigvals(x, /) -> array` (`:325-376`; added 2025.12 `:360`): eigenvalues `(..., M)`, complex dtype same precision (`:353-354`); order unspecified (`:358`).
- No `b`, left/both, homogeneous, or overwrite flags in Array API.
- RSTSR modeling: Faer `eig`/`eigvals` explicitly say "the array-API `linalg.eig`" (`L2/faer_impl/eig.rs:1-2`; `eigvals.rs:1-2`); output shapes/dtypes match; RSTSR returns `EigResult` (destructurable via `.into()` to `(w, v)`) rather than the tuple type; RSTSR adds NumPy/SciPy-style unit-norm normalization (not an Array API requirement for non-normal matrices; the spec's "must be orthogonal" is not a contract RSTSR meets or claims); RSTSR uses device-dependent axes for stacks, whereas Array API fixes `(..., M, M)` (Axes convention assumed row-major/inner); Faer supports either device order via `set_default_order`.
- RSTSR CPU BLAS devices also implement bare `eig(a)`/`eigvals(a)`, so Array API-style calls work on every device (with device-order axis caveat).

### 10.5 CuPy `3988a7ca3` (`~/Git-Others/cupy`, `v14.3.0-2`) — CUDA route reference

- `cupy.linalg.eig(a)` (`cupy/linalg/_eigenvalue.py:274-316`), `eigvals(a)` (`:359-400`); standard only, right only, no `b`/left/homogeneous; batch axes last two; unsorted and can differ from NumPy (`:293-295`).
- `_geev` (`:126-222`): requires cuSOLVER `geev` availability, raises `RuntimeError('geev is not available')` if unavailable, `NotImplementedError` on HIP (`:133-136`); converts A to col-major copy; real input uses real A + real pair-packed VR with complex W (`:141-190`), complex input native complex; calls `cusolver.xgeev`/`xgeev_bufferSize` per batch slice (`:166-190`), checks dev_info under `cupyx.errstate` policy (no host finite check, no normalization); empty input (`a.size == 0`) returns uninitialized empty arrays without calling the solver (`:305-311`).
- RSTSR CUDA follows this route (Xgeev, real A pair-packed VR expansion, unsorted, no host finite check, empty shortcut) and adds: standard `Homogeneous`, `EigSide::None`/`Right` side selection, `EigSide::Left/Both`/generalized `UnImplemented` refusals, explicit per-slice `info` poison/raise protocol, f32/c64 batched handling on device, and HIP support via hipSOLVER Xgeev (CuPy refuses HIP). RSTSR does not promise normalization; CuPy doesn't either. See `CUDA/linalg/doc.md:662-700`; `crates-device/rstsr-hip/support.md:753-770`.

### 10.6 Caller-visible differences (candidate list for `# Notes of API accordance` / inline differences)

1. **Output dtype**: RSTSR always returns `Complex<T::Real>`; current NumPy (code), Array API, and SciPy ≥ 2.0 agree in always returning complex; NumPy's docstring and older SciPy pre-2.0 cast to real are stale. Do **not** list dtype as a difference from NumPy/Array API/SciPy 2.0+; the real differences are (a) NumPy computes single-precision inputs in double precision, RSTSR uses native precision, and (b) RSTSR's `EigResult` container/extra fields.
2. **Finite checks**: NumPy `_assert_finite` and SciPy `check_finite=True` reject nonfinite by default; RSTSR performs no finite check on CPU/CUDA/HIP; Faer rejects nonfinite via `FaerError` (EVD). CUDA/HIP pass nonfinite through with `info=0` in measurements; CPU LAPACK behavior may be backend-dependent.
3. **Sides**: NumPy has no left/both (right only); SciPy uses two booleans; RSTSR uses a single `EigSide` (plus `"none"/"left"/"right"/"both"` strings and `FlagSide::L/R` on BLAS/CUDA/HIP); default right matches NumPy/SciPy; `EigSide::None` matches `left=False, right=False`/`eigvals`.
4. **Generalized**: NumPy/Array API have no `b`; SciPy takes `b`; RSTSR takes `(a, b)` tuple; only CPU BLAS implements it (Faer compile-time absent; CUDA/HIP runtime `UnImplemented`).
5. **Homogeneous**: SciPy flag, shape `(..., 2, N)` (NumPy axes); RSTSR unit marker `Homogeneous`, shape follows device order: `(..., 2, N)` RowMajor, `(2, N, ...)` ColMajor; CUDA/HIP support standard only; Faer absent.
6. **Result container**: NumPy namedtuple `(eigenvalues, eigenvectors)`; SciPy returns variable tuple depending on `left`/`right`; RSTSR always `EigResult { eigenvalues, left, right }` (Option fields), with `.into()` conversions to `(W, VL, VR)`, `(W, T)`, `(W, T, T)`; `eigvals` returns a bare tensor (like NumPy/SciPy).
7. **Ordering**: no implementation sorts; RSTSR returns backend order (LAPACK/QZ, Faer Schur, vendor Xgeev) and does not promise NumPy/SciPy order; on real input, CPU LAPACK returns conjugate pairs with positive imaginary part first; tests sort before comparing.
8. **Normalization**: NumPy/SciPy standard right vectors unit norm; SciPy generalized rescales both sides to unit norm; RSTSR CPU standard = LAPACK unit norm + largest component real, generalized = both sides unit norm; Faer = unit norm, no phase; CUDA/HIP = vendor Xgeev output (tests assert unit norm on tested fixtures; no documented phase contract). SciPy's "left not normalized" doc wording is not RSTSR's behavior (RSTSR left is unit norm).
9. **NaN convention in homogeneous/singular generalized**: SciPy decides `nan` vs `nan+nanj` by `np.all(alpha.imag == 0)` over the whole stack; RSTSR decides per matrix slice.
10. **Empty inputs**: SciPy early-returns empty arrays (and homogeneous `(...,2,0)`); RSTSR returns zero-filled outputs with device-order shapes without driver calls; CUDA/HIP unsupported forms refuse before empty; Faer support only typed/untested.
11. **Batch broadcasting**: SciPy/NumPy align leading batch dims from the right; RSTSR aligns in device order (right under RowMajor, left under ColMajor); matrix axes position follows device order. SciPy `eig` batch support since 1.16.0 (verified), RSTSR supports stacks on all devices except where form is unsupported.
12. **Overwrite/ownership**: SciPy `overwrite_a`/`overwrite_b` are opt-in hints (in-place only for 2-D F-contiguous); RSTSR takes ownership/mutability from argument kind; in-order mutable may be destroyed, off-order mutable is copied and not written back, owned/read-only are copied (source); `DeviceFaer` read-only only.
13. **Array API orthogonal claim**: RSTSR makes no orthogonality claim for general matrices; only eigenvectors/normalization as above; Array API's "must be orthogonal" text does not hold for general matrices and should not be repeated as RSTSR behavior.
14. **CUDA/HIP scope**: standard-only (right/None + standard Homogeneous); generalized/left/both refuse with `UnImplemented`; no host finite check/info read-back by default (poison/`linalg_check_info` protocol); CUDA requires CUDA 12.6 Update 2/cuSOLVER 11.7+ (runtime probe); HIP needs hipSOLVER Xgeev; HIP preserves in-order mutable input; CUDA/HIP shared source means DeviceHip is DeviceCuda.
15. **Error vocabulary**: NumPy `LinAlgError`; SciPy `ValueError`/`LinAlgError`; RSTSR `InvalidLayout`/`InvalidValue`/`DeviceMismatch`/`MemoryError`/`UnImplemented`/`FaerError` and anchor panics `"RSTSR Error: ..."`; `_f` variants expose the same conditions as errors.
16. **Faer scope**: bare standard `eig(a)`/`eigvals(a)` only; no mutable form; unit-norm normalization deliberately added by RSTSR (faer itself does not normalize); stack/error behavior source-only. Faer's `eig` follows Array API `eig` call shape and dtype/shape, not SciPy's side/generalized/homogeneous extensions.

### 10.7 Stale or misleading source statements to correct in docs (do not copy)

- `L2/blas_impl/eig.rs:17-19`: "SciPy casts them to a real dtype when a real input has a real spectrum." Stale since SciPy 2.0.0 (`scipy/linalg/tests/test_decomp.py:205-226`; NumPy code also always complex). The live draft `docs/eig.md:176-180` / `docs/eigvals.md:137-139` repeat this and additionally claim NumPy/Array API return real — all false (see §11.3).
- `L2/traits_def.rs:334-335` (HEAD): `Homogeneous` "BLAS devices only" — false for CUDA/HIP standard homogeneous; qualify as "CPU BLAS devices and CUDA/HIP standard; not DeviceFaer; generalized homogeneous refused on CUDA/HIP".
- `L2/traits_def.rs:270-273` (HEAD): `EigSide` says "On the BLAS devices ...; the faer device takes bare..." — omits CUDA/HIP's syntactic acceptance + runtime refusal of Left/Both, and omits that `eigvals` has no side slot. Working-tree edit already broadens this.
- `L2/traits_def.rs:200-201` (HEAD): "left is None on the faer device ... every side that was not requested is None" — true, but should also say CUDA/HIP always return `left: None` (because left requests fail). Working-tree edit covers this.
- `L2/blas_impl/eig.rs:35-39` / `L2/ref_impl_blas.rs:378-382`: "owned or mutable input ... may be overwritten ... every other input copied" — for `Tensor` owned, the current implementation copies (via `to_dyn` view); for mutable in-order it overwrites; for hipSOLVER it leaves intact. Docs should state the contract ("treat every input as destroyed") and avoid asserting an owned allocation is overwritten or that every device destroys it.
- `L2/blas_impl/eig.rs:21-22` / `ref_impl_blas.rs:269-270`: "per matrix slice" NaN real/complex decision is accurate source; note SciPy difference rather than claiming full SciPy parity.
- No source comment found claiming `eig` is orthogonal; okay.

---

## 11. Runtime-unverified, uncertainties, and live worktree snapshot

### 11.1 Runtime-unverified (not executed; do not present as verified)

1. **No build, test, doctest, or runtime command was run.** All behavior claims are source/test-reading derived unless a tracked test is cited as existing coverage; test pass/fail status on current hardware is not verified here.
2. **Faer:** stacked `eig`/`eigvals` (shapes/order), empty inputs, non-square/ndim<2 errors, `FaerError`/nonfinite inputs, f32/c32, zero-norm column handling, output contiguity, and the absence of `TensorMut` compile errors were not executed. Only f64/c64 1024×1024 2-D standard `test_eig`/`test_eigvals` exist in tracked tests.
3. **CPU f32/c32 eig/eigvals:** no shared tests; only CUDA/HIP entry tests cover f32/c32. CPU f16/bf16 compile failure is trait-derived.
4. **Owned `Tensor` copy vs in-place:** source-derived from `to_dyn()` + `is_ref()`; not runtime-probed with allocation/pointer witnesses. Off-order mutable "no write-back" is source-derived from absence of `clone_to_mut`; no tracked test checks that the caller view is unchanged for eig/eigvals.
5. **CUDA/HIP Xgeev failure path:** no reliable `info > 0` Xgeev case was found; poison/NaN-fill and `linalg_check_info` raise are verified only at kernel/report level (and by code reading), not end-to-end; HIP eig nonfinite/failure behavior not measured; exact cuSOLVER/hipSOLVER normalization/phase behavior is vendor-dependent and not guaranteed; the "largest component real" statement is LAPACK-only and was not verified for CUDA/HIP.
6. **CUDA/HIP empty homogeneous / `eig` empty:** source-derived shapes `(2,0)`/`[0]`; entry test covers only empty `eigvals` standard and unsupported empty forms. HIP mutable preservation is from HIP predicate/docs, not run here.
7. **CPU LAPACK non-convergence/illegal-argument/info paths** for eig/eigvals: mapping is shared and source-derived; no test drives GEEV/GGEV info>0 for eig.
8. **Error message exactness:** several messages (device mismatch, broadcast failure, static rank, invalid side string) are source-derived and not asserted by tests; message line numbers may shift after writer edits.
9. **Real-input conjugate pair ordering / largest-component-real normalization** on CPU is inferred from LAPACK docs and driver source; tests assert unit norm and fingerprints, not pair order or phase explicitly.
10. **Faer `eigen()` vs `eigenvalues()` equality**: not cross-checked; tests compare each to fingerprints, not to each other; tiny rounding differences possible (faer code paths differ in computing eigenvectors).
11. **CPU BLAS driver availability per crate** (OpenBLAS/MKL/BLIS/AOCL/Accelerate/KML) was verified by file presence and shared impl source only; not built/run, and platform-specific availability of Accelerate/KML was not verified on this host.
12. **GEEV/GGEV `jobvl`/`jobvr` and GGEV beta conversion** on CPU: source-derived; no direct FFI run.
13. **SciPy `eig` for f32/c32**: SciPy's dtype normalization was not fully resolved (whether SciPy runs f32 in f32 or upcasts); only NumPy's double-precision intermediate and SciPy's always-complex test were verified. Do not state a SciPy single-precision claim without checking `find_best_lapack_type`/`_normalize_lapack_dtype`.
14. **NumPy empty eig/eigvals** behavior and exact empty homogeneous shapes: not checked in NumPy source/tests in this scout; RSTSR's own empty behavior is source-derived (and SciPy's empty shapes were verified at `_decomp.py:256-270`).
15. **Runtime status of the writer's current worktree** (`docs/eig.md`, `docs/eigvals.md`, `traits_def.rs` edits, `doc_draft/eig*.rs`, other L2 files): in-flight; not built, not wired, not reviewed. §11.3 is a snapshot only.

### 11.2 Other uncertainties / open questions

- `EigSide` `#[non_exhaustive]` means downstream matches need `_`; docs should mention `#[non_exhaustive]` (already in HEAD doc `:275-276`).
- `EigResult` has no `Debug`/`Clone` derives; docs shouldn't show `{:?}` on `EigResult` unless fields are debug and manual formatting. (No derives at `:211-215`.)
- `EigResult` conversion docs: the HEAD `EigResult` type doc says `(W, T)` "from `EigResult<W, Option<T>, Option<T>>` when exactly one side is present (the default form gives `(w, vr)`)" — true for `eig(a)`/`eig((a, Right))`/`Left`; for `eig((a, Left, Homogeneous))` it gives `(w, vl)`; both sides gives `(w, vl, vr)`. With `EigSide::None`, use `.eigenvalues` (or `(W, VL, VR)`).
- On `DeviceFaer`, `eig(a)` for a 1-D static `Ix1` compiles and errors at runtime; for `Ix0` it doesn't compile (same for all devices). Docs can say "at least 2-D; 0-D static has no impl" but should not promise a runtime error for `Ix0`.
- `Homogeneous` + `FlagSide`/`&str` for `eig`: all compile on CPU/CUDA/HIP; on Faer none compile.
- Generalized `eig` with `b` non-square and static rank in play: CPU static check can fire before `b`'s matrix-shape check; runtime docs should describe the valid contract rather than the internal check precedence.
- `CUDA/linalg/doc.md`/`hip-doc.md` and `rstsr-hip/support.md` are developer-facing; they are authoritative for CUDA/HIP runtime constraints, and not rendered in `rstsr-linalg-traits` docs (device crates are not bound by linalg profile §1 scope). User-facing anchors should still state the caller-visible limitations briefly under `# Device support` (profile §3).
- `docs/eig.md`/`eigvals.md` linking: the docs may link `rstsr_core::order_semantics` and `rstsr_common::flags::{RowMajor, ColMajor, FlagSide}`; these paths exist (`rstsr-common/src/flags.rs`; `rstsr-core` `order_semantics` module), but `rustdoc` link resolution for intra-doc links depends on `rstsr-common`/`rstsr-core` being direct dependencies (they are, `L2/Cargo.toml`); `#[allow(rustdoc::redundant_explicit_links)]` was added in the worktree for explicit links. Not compiled here.
- `EigSide` doc says `Left` is "the SciPy `left=True, right=False` form"; SciPy's `left` argument is a flag, so that mapping is conceptual only. Fine.
- No `EigArgs`/builder for `eig` exists (unlike `EighArgs`); do not document one.

### 11.3 Live worktree snapshot and draft spot-check (volatile; not evidence of HEAD)

Snapshot taken 2026-12-19 01:24 +08:00 (17:24Z):
- `git status --short` under `/home/a/rstsr_pack/rstsr`:
  - ` M rstsr-linalg-traits/src/traits_def.rs` (400-line diff; includes expanded `EigResult` `:195-...`, `EigSide`, `Homogeneous` docs plus other L2 types such as `EighArgs`, `PinvResult`, `SLogDetResult`, `SVDResult`, `QrMode`, `VectorNormArgs`; the six `Eig*` table rows were still `[]` at snapshot).
  - `?? rstsr-linalg-traits/src/docs/eig.md` (11,197 bytes, mtime 01:20), `?? rstsr-linalg-traits/src/docs/eigvals.md` (8,346 bytes, mtime 01:20).
  - `?? rstsr-linalg-traits/tests/doc_draft/eig.rs` (74,127 bytes, mtime 01:24), `eigvals.rs` (41,368 bytes, mtime 01:24); also new untracked `doc_draft/schur.rs`, `svd.rs`, `svdvals.rs` (L2 writer in-flight for other families).
  - `tests/doc_draft.rs` still declared only the old modules (no `eig`/`eigvals`/`schur`/`svd` modules) at snapshot.
  - `tests/tmp_l2*.rs` exist but are gitignored (`.gitignore:10 tmp*`) and are not evidence.
- The writer's working-tree edits to `EigResult`/`EigSide`/`Homogeneous` are much fuller than HEAD and largely match §2 (field doc comments, ownership sentence, conversion panics, availability); the six table rows and `doc_draft.rs` wiring were still pending. **Re-anchor `traits_def.rs` line numbers after the writer's commit.**

Draft spot-check of the untracked `docs/eig.md`/`docs/eigvals.md` as of that snapshot (writer is actively editing; verify before finalizing; these are **documentation issues**, not source facts):

1. **Wrong NumPy/Array API dtype claim (must fix).**
   - `docs/eig.md:176-180`: "NumPy and the Array API return a real spectrum and real eigenvectors when a real input has a real spectrum, and SciPy casts the eigenvectors to a real dtype in that case. RSTSR always returns the complex counterpart..." — **false** for NumPy v2.5.2 (code casts to complex at `~/Git-Others/numpy/numpy/linalg/_linalg.py:1500-1510`, `:1256-1265`; the docstring at `:1381-1384` is stale), for Array API (eigenvalues/eigenvectors must be complex, `~/Git-Others/array-api/src/array_api_stubs/_2025_12/linalg.py:221-223,353-354`), and for current SciPy (2.0.0 policy: `scipy/linalg/tests/test_decomp.py:205-226`). `docs/eigvals.md:137-139` repeats the NumPy/Array API part.
   - Fix: RSTSR matches NumPy/Array API/current SciPy in returning complex dtype; the actual dtype nuance is NumPy's double/cdouble intermediate for single-precision input (`_linalg.py:201-222`) versus RSTSR's native-precision solvers.
2. **SciPy signature shown with a keyword-only `*` (wrong).**
   - `docs/eig.md:195` (`scipy.linalg.eig(a, b=None, *, left=False, right=True, homogeneous_eigvals=False, ...)`) and `docs/eigvals.md:131` (`scipy.linalg.eigvals(a, b=None, *, homogeneous_eigvals=False, ...)`) insert `*` that SciPy does not have; actual signatures at `~/Git-Others/scipy/scipy/linalg/_decomp.py:72-73` and `:830-831` are positional-or-keyword for all params. Also the eig snippet omits `overwrite_a/overwrite_b/check_finite`; either show the real signature or use `...` consistently.
3. **"eigvals runs a different code path ... may differ at rounding" overstated.**
   - `docs/eig.md:158-162` and `docs/eigvals.md:5-7`. On CPU BLAS and CUDA/HIP, `eigvals` uses the **same** stack walker and GEEV/GGEV with `jobvr='N'` instead of `'V'` (`L2/blas_impl/eigvals.rs:34-49`; `L2/blas_impl/eig.rs:52-70`; `CUDA/linalg/func_impl/eigvals.rs:16-30`); only Faer calls a distinct API (`eigenvalues()` vs `eigen()`). Better: "same driver and spectrum computation, with eigenvector computation skipped; measured/tested agreement is within tolerance (CUDA rotation exact), no bitwise guarantee; Faer uses its separate `eigenvalues()` entry."
4. **"LAPACK `?GEEV` and `?GGEV` return ... in the order of the Schur form" imprecise.**
   - `docs/eig.md:134-137`, `docs/eigvals.md:110-113`. GGEV uses the generalized Schur/QZ decomposition (`~/Git-Others/lapack/SRC/dggev.f:198-211` references QZ/DHGEQZ); also the bullet omits CUDA/HIP and Faer orders (CUDA/HIP vendor `Xgeev`; Faer its own Schur order; none sorted). Suggest "CPU BLAS returns LAPACK's solver order (QR/Schur for `?GEEV`, QZ for `?GGEV`); CUDA/HIP returns vendor `Xgeev` order; Faer returns its Schur order; none is sorted."
5. **Standard normalization bullet reads as if all devices return `?GEEV`'s unit-norm + largest-component-real vectors.**
   - `docs/eig.md:138-144`: "The standard-problem eigenvectors are the ones `?GEEV` returns: every column has unit Euclidean norm and, for a complex eigenvector, its largest component is real. ... The generalized eigenvectors are the ones `?GGEV` returns, rescaled by RSTSR to unit Euclidean norm on both sides..." On CPU BLAS this is accurate. On Faer there is no `?GEEV`: unit norm is RSTSR-applied, no real-largest phase; on CUDA/HIP there is no `?GEEV`/`?GGEV` and no RSTSR normalization (vendor Xgeev; postprocess only expands real packed VR). Scope the LAPACK phase/norm statement to CPU BLAS; state Faer = unit norm/no phase; CUDA/HIP = vendor output, shared tests assert unit norm on tested fixtures but no largest-real/phase guarantee. The draft's "Faer does not normalize..." sentence is fine, but the preceding sentence's `?GEEV` framing needs scoping. Also "LAPACK itself scales the largest component to |re|+|im|=1" is true for `?GGEV` (`dggev.f:149-150,170-171`), not for `?GEEV` (standard is unit norm), and RSTSR applies the rescale only on CPU generalized.
6. **`Homogeneous` draft wording contradicts itself / needs "non-homogeneous".**
   - `docs/eig.md:153-155` and `docs/eigvals.md:114-119`: "With the Homogeneous marker the spectrum is the (alpha, beta) pair and is never divided out. ... For the generalized problem the eigenvalues are alpha / beta, and the quotient is taken..." — ambiguous as written (looks like homogeneous generalized is divided). Say: "With the marker, no quotient is formed; without the marker, the generalized eigenvalues are `alpha / beta`, ...".
7. **"`DeviceCuda` and `DeviceHip` implement ... standard problem ... with or without Homogeneous"** (`docs/eig.md:107-111`) — accurate, but also state that the form compiles for all 16/4 combinations and refusal happens at run time (before conversion/empty); the draft does say "A generalized form and a left or both-sided request are refused at run time with UnImplemented, before any conversion and also for an empty input", which is good. Consider adding HIP's "mutable input preserved" and CUDA/HIP's `linalg_check_info`/poison distinction; draft has poison paragraph but doesn't name `linalg_check_info` flag nor the exact `InvalidValue` shape `{backend} linalg: Lapack GEEV failed at slice {i} (info = {v})`; nor the vendor requirement (CUDA 12.6 Update 2+/HIP Xgeev) which belongs in device support. Not errors, but useful missing details.
8. **SciPy left-normalization/read-only wording**: draft says "SciPy takes left and right flags, which RSTSR replaces by a single side value"; fine. It doesn't mention SciPy's stale "left not normalized" doc; for RSTSR state left is unit norm (both standard and generalized).
9. **`# Panics` list and CUDA/HIP**: draft says "in the generalized form, a and b live on different devices..." and "on CUDA/HIP a generalized form or a left or both-sided request is used" — true; note on CUDA/HIP the generalized/left error comes first (so device mismatch/square errors for those forms are masked by `UnImplemented`). Also `eig`'s panic list says "the matrix axes of a are not square, or the input has fewer than two dimensions" — for static Ix0 there is no impl (compile error), which could be a footnote; not a draft error per se.
10. **Missing caller-visible differences worth adding to API accordance**: no `check_finite` equivalent; result container difference (`EigResult` vs namedtuple/tuple); Faer read-only/no-mutable scope; CUDA/HIP standard-only; generalized/homogeneous normalizations per device; `EigSide::None` vs NumPy right-only; `eigvals` bare tensor vs `eig` `EigResult`. Draft has most but not the finite-check difference and not the container difference explicitly.
11. **Verified draft statements (for confidence)**: SciPy batch capability since 1.16.0 (`~/Git-Others/scipy/doc/source/release/1.16.0-notes.rst:75-76,673`); `Homogeneous` never divided; beta=1 standard; per-slice NaN rule; per-device availability; static-rank error; zero-size zero-filled; `eigvals` bare tensor; result shapes under both orders; SciPy homogeneous shape/equation (`_decomp.py:106-119`).
12. **Tables/lines in drafts may be stale after writer's 01:24 edits to `traits_def.rs`; the four table rows still `[]` at snapshot**, and `doc_draft/eig.rs`/`eigvals.rs` were not yet wired into `tests/doc_draft.rs`. Ensure rows become `#[doc = include_str!("docs/eig.md")]`/`eigvals.md`, trait/`_f` rows get minimal inline docs, doc_draft modules declared, and tracking rows updated (`doc_coverage.csv` family + type rows).

---

*End of L2-SCOUT-A report.*

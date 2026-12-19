# G4 evidence facts — `eigh` / `eigvalsh` capability pilot

Status: read-only evidence scout at RSTSR HEAD `a0002a4d` (clean working tree).
Paths are relative to `/home/a/rstsr_pack/rstsr`; `[traj]` is
`rstsr-improve-trajectory/2026-12-17-docs-revamp`.

**Method / limits.** Inspected device traits, linalg implementations, tests,
CI workflows, accepted docs, and support statements. **No test, build, doctest,
CI job, or GPU command was executed in this scout; no RSTSR file was modified.**
"runtime-CI" below means a checked-in workflow runs the named command on
PR/push; it does not assert a green run at this HEAD. Vocabulary follows
[traj] `CHARTER.md:86-93,152-160`: status `implemented` / `conditional` /
`not implemented` / `not applicable`; verification `runtime-CI` /
`runtime-manual` / `host-CI-only` / `compile-only` / `not verified`.

**Bottom line.** This slice needs **five semantic forms per family** (standard
read / standard mut / standard owned / generalized read / builder). Faer
implements standard read+owned, generalized `eigh`, and standard `eigvalsh`
only; CPU BLAS implements all forms (KML `eigvalsh` tuples are 2-D only);
CUDA/HIP implement all forms with driver and runtime-gate caveats; Serial and
non-compute devices have none. Only **Faer and OpenBLAS** have T1 runtime-CI
commands covering this slice; **Accelerate** has T2 context-gated CI wiring;
**MKL/BLIS/AOCL/KML are not runtime-verified**; **CUDA/HIP are host-CI-only**
with unrecorded manual hardware evidence. One source/test mismatch (KML n-D
standard `eigvalsh`) remains unresolved.

---

## 1. Device register

Public README device table: `rstsr/readme.md:41-52` (10 rows). Raw types and
aliases are separated below.

| Register row | Kind / class | Public feature(s) | `eigh` | `eigvalsh` | Source anchors |
|---|---|---|---|---|---|
| `DeviceCpuSerial` | Concrete; class **Serial** | always built | no | no | `rstsr-core/src/device_cpu_serial/device.rs:5-8`; no `rstsr-linalg-traits` dependency in `rstsr-core/Cargo.toml` |
| `DeviceCpuRayon` | Concrete **base** type; no public class, not a compute device (`DeviceAPI` deliberately not implemented) | `rstsr/rayon` / `rstsr-core/rayon` (implied by `faer`) | no | no | `rstsr-core/src/feature_rayon/device.rs:36-46`; `rstsr-core/Cargo.toml:40-41` |
| `DeviceFaer` | Concrete; class **Faer** | `rstsr/faer` (on by default) + `rstsr/linalg`; impls need `rstsr-linalg-traits/faer` | standard read/owned + generalized; no mutable, no builder | standard read/owned only; no generalized, no mutable, no builder | `rstsr-core/src/device_faer/device.rs:5-8`; `rstsr/Cargo.toml:45-46`; `rstsr-linalg-traits/src/faer_impl/{eigh.rs,eigvalsh.rs}` |
| `DeviceOpenBLAS` | Concrete; class **CPU BLAS** | `rstsr/openblas` + `rstsr/linalg` | all 5 forms | all 5 forms | `crates-device/rstsr-openblas/src/lib.rs:23`; `Cargo.toml:34,38` |
| `DeviceMKL` | Concrete; CPU BLAS | `rstsr/mkl` + `linalg` | all 5 | all 5 | `crates-device/rstsr-mkl/src/lib.rs:23`; `Cargo.toml:31,35` |
| `DeviceBLIS` | Concrete; CPU BLAS | `rstsr/blis` + `linalg` | all 5 | all 5 | `crates-device/rstsr-blis/src/lib.rs:23`; `Cargo.toml:31,35` |
| `DeviceAOCL` | Concrete; CPU BLAS | `rstsr/aocl` + `linalg` | all 5 | all 5 | `crates-device/rstsr-aocl/src/lib.rs:23`; `Cargo.toml:31,35` |
| `DeviceAccelerate` | Concrete; CPU BLAS | `rstsr/accelerate` + `linalg` | all 5 | all 5 | `crates-device/rstsr-accelerate/src/lib.rs:23`; `Cargo.toml:31,35` |
| `DeviceKML` | Concrete; CPU BLAS | `rstsr/kml` + `linalg` | all 5, n-D | all 5, **2-D only** | `crates-device/rstsr-kml/src/lib.rs:25`; `Cargo.toml:31,35` |
| `DeviceCuda` | Concrete; class **CUDA** | `rstsr/cuda` + `rstsr/linalg` | all 5 | all 5 | `crates-device/rstsr-cuda/src/device.rs:38`; `lib.rs:505` (`pub mod linalg` unconditional); `rstsr/Cargo.toml:64` |
| `DeviceHip` | Concrete HIP device; class **HIP**; public name is a type alias to `rstsr_hip::device::DeviceCuda` (shared source) | `rstsr/hip` + `rstsr/linalg` | all 5 | all 5 | `crates-device/rstsr-hip/src/lib.rs:55,77`; `src/device.rs` symlink to CUDA; `rstsr/Cargo.toml:66` |
| `DeviceCudaPinned` | Concrete transfer endpoint; no compute/op traits | `cuda` | not applicable | not applicable | `crates-device/rstsr-cuda/src/pinned/device.rs:17-26` |
| `DeviceHipPinned` | HIP transfer endpoint; public alias to HIP crate's `DeviceCudaPinned` | `hip` | not applicable | not applicable | `crates-device/rstsr-hip/src/prelude.rs:76`; `src/pinned` symlink |

### Feature / wiring notes

- `rstsr` feature `linalg` enables `dep:rstsr-linalg-traits` and device-crate
  `linalg` for whichever CPU BLAS devices are enabled
  (`rstsr/Cargo.toml:97-104`). CUDA/HIP linalg impls live in their device crates
  unconditionally (`rstsr-linalg-traits` is a normal dependency); `rt::linalg`
  still requires the facade `linalg` feature (`rstsr/src/lib.rs:31-35`).
- CPU BLAS auto-impls are `#[cfg(feature = "linalg")]`
  (`crates-device/rstsr-openblas/src/lib.rs:14-15`; KML `lib.rs:14-17`).
  Shared auto list: `linalg_auto_impl/mod.rs:1-37`. KML's list omits `eigvalsh`
  (`crates-device/rstsr-kml/src/linalg_auto_impl/mod.rs:1-36`) and wires the
  specialized file (`linalg_spec_impl/mod.rs:1`). All auto-impl files are
  symlinks into `rstsr-linalg-traits/src/blas_impl/`.
- `rstsr` default features include `faer` + `faer_as_default`
  (`rstsr/Cargo.toml:39`), so default `DeviceCpu` is `DeviceFaer`. docs.rs facade
  features: `default, openblas, linalg, sci, tblis, dlpack`
  (`rstsr/Cargo.toml:137-140`); CUDA/HIP device-crate docs use `docs` +
  cutensor/hiptensor (`crates-device/rstsr-cuda/Cargo.toml:123-124`,
  `rstsr-hip/Cargo.toml:62-63`). **Docs.rs feature omission of another device
  is not evidence of non-implementation** ([traj] `CHARTER.md:70-73`).

### Aliases — do not register as separate concrete devices

- `DeviceCpu` = `DeviceFaer` when `faer_as_default`, else `DeviceCpuSerial`;
  never a CPU BLAS device (`rstsr-core/src/lib.rs:45-49`).
- Facade `DeviceBLAS` = the single enabled CPU BLAS type; defined only when
  **exactly one** of openblas/mkl/blis/aocl/kml/accelerate is on; not defined
  when several are enabled (`rstsr/src/prelude.rs:62-112`; per-device
  `pub(crate) use … as DeviceBLAS`, e.g. `rstsr-openblas/src/lib.rs:37`).
- `DeviceRayonAutoImpl` is `pub(crate)` (`rstsr-core/src/device_faer/device.rs:10`;
  each BLAS crate aliases its device, e.g. `rstsr-openblas/src/lib.rs:38`).
- `DeviceHip`/`DeviceHipPinned` are public aliases within HIP;
  `rstsr_hip::prelude` also exposes `DeviceCuda` and `DeviceHip` as the same
  type (`rstsr-hip/src/prelude.rs:58,70,76`). CUDA and HIP are distinct nominal
  types in distinct crates and coexist (`crates-device/rstsr-hip/support.md:62-65`).

---

## 2. Recommended minimal semantic forms

Five forms per family. `uplo` and generalized `eig_type` are parameters inside
a form (default or explicit), not separate form IDs; ownership/mutable is split
because it changes the caller contract and device availability; `EighArgs` is
one builder form. This covers every accepted overload
(`rstsr-linalg-traits/src/docs/eigh.md:224-232`, `eigvalsh.md:171-181`) without
per-Rust-type rows.

| Form ID | Current caller spellings covered | Caller meaning / ownership | Optional params |
|---|---|---|---|
| `eigh.standard.read` | `eigh(a)`, `eigh((a, uplo))` with `&a`/view | Read-only `a` (`&TensorAny`/`TensorView`); n-D stack allowed; input untouched; fresh eigenvalues + eigenvectors. | `uplo`: device default or explicit |
| `eigh.standard.mut` | `eigh(a.view_mut())`, `eigh((a.view_mut(), uplo))` | Mutable view. Eigenvectors are written back into `a` and returned in that storage; off-order layout is solved in a work buffer and written back. | `uplo` |
| `eigh.standard.owned` | `eigh(owned_a)`, `eigh((owned_a, uplo))` | Owned tensor transferred; caller must not reuse it. On CPU BLAS/CUDA/HIP the consumed tensor is the eigenvector output; on Faer outputs are freshly allocated. | `uplo` |
| `eigh.generalized.read` | `eigh((a,b))`, `(a,b,uplo)`, `(a,b,uplo,eig_type)` | Read-only refs/views only; both untouched; fresh outputs; `b` must be positive definite. | `uplo`; `eig_type` default `1` or `1/2/3` |
| `eigh.builder` | `eigh(EighArgs…)` / `eigh(EighArgs_…)` | 2-D operands only. `a` required (`TensorReference`: read-only or mutable view; **no owned operand**); `b` optional (same kinds). Eigenvectors returned in mutable `a`, fresh if `a` is read-only; mutable `b` is overwritten with its Cholesky factor when layout matches device order, untouched with a work copy when off-order. `eigvals_only` must be `false`. | `b,uplo,eig_type,subset_by_index,subset_by_value,driver` |
| `eigvalsh.standard.read` | `eigvalsh(a)`, `eigvalsh((a, uplo))` with `&a`/view | Read-only `a`; unchanged; fresh eigenvalues only. | `uplo` |
| `eigvalsh.standard.mut` | `eigvalsh(a.view_mut())`, `eigvalsh((a.view_mut(), uplo))` | Mutable `a` is **scratch**; contents after the call are unspecified (LAPACK may leave it untouched when only values are requested). | `uplo` |
| `eigvalsh.standard.owned` | `eigvalsh(owned_a)`, `eigvalsh((owned_a, uplo))` | Owned `a` consumed; scratch on CPU BLAS/CUDA/HIP; Faer consumes and returns fresh eigenvalues. No output aliasing. | `uplo` |
| `eigvalsh.generalized.read` | `eigvalsh((a,b))`, `(a,b,uplo)`, `(a,b,uplo,eig_type)` | Read-only refs/views only; both untouched; fresh eigenvalues; `b` PD; **not Faer**. | `uplo`; `eig_type` default `1` or `1/2/3` |
| `eigvalsh.builder` | `eigvalsh(EighArgs…)` / `eigvalsh(EighArgs_…)` | 2-D; `eigvals_only` must be `true`; `a`/`b` per `EighArgs`; `a` mutable is scratch; `b` mutable as above; `driver` applies here too. **No Faer builder.** | `b,uplo,eig_type,subset_by_index,subset_by_value,driver` |

### Builder facts

- `EighArgs_` fields/defaults: `a` required, `b=None`, `uplo=None`,
  `eigvals_only=false`, `eig_type=1`, `subset_by_index/subset_by_value=None`,
  `driver=None` (`rstsr-linalg-traits/src/traits_def.rs:439-469`); `EighArgs` is
  the generated builder alias (`:471-498`).
- `a`/`b` are `TensorReference` (Ref/Mut only; no owned variant)
  (`rstsr-core/src/tensorbase.rs:86-87`; `From` impls `:268-295`); `EighArgs_`
  is `Ix2`, so builder operands are 2-D **by type**.
- Eigenvector output type is `TensorMutable`
  (`rstsr-core/src/tensor/tensor_mutable.rs:16-28`), with off-order write-back
  via `clone_to_mut` (`:88-96`, `:227-247`).

### Alternative granularity issue (why five forms; options and trade-offs)

The overload list has five tuple spellings plus the builder. Form IDs must not
mirror Rust overloads (`&TensorAny` vs `TensorView` vs owned `Tensor`), but the
team should deliberately choose a granularity. Three defensible options:

1. **Recommended: five forms / family** (above). Splits standard by ownership
   because caller contract and availability differ (Faer has owned but not
   mutable; mutable/owned `eigh` aliases the input on CPU BLAS/CUDA/HIP but not
   Faer; `eigvalsh` mutable/owned is scratch). Optional `uplo` and generalized
   `eig_type` stay as parameters of a form. Result: 10 form records; CPU BLAS
   tuples are one record per form, builder one record per family.
2. **Coarser: four forms / family** — merge `standard.mut` and `standard.owned`
   into one `standard.consuming` form. Rationale: both transfer/destroy input
   ownership. Cost: Faer becomes a *partial* status for `eigh` (owned works with
   fresh outputs; mutable is not implemented), so the record needs a
   per-ownership sub-condition rather than a clean status; the caller-visible
   alias behavior differs between owned and mutable on CPU BLAS/CUDA/HIP
   (`eigh` mutable returns the same view storage; owned returns the tensor). If
   the ledger schema forbids partial statuses inside a form, do **not** merge
   these.
3. **Finer: 7+ forms / family** — split out `uplo` default vs explicit, or
   generalized default `eig_type=1` vs explicit `itype`, or builder standard vs
   generalized (`ev/evd` vs `gv/gvd` driver sets), or KML `eigvalsh` 2-D as
   separate n-D forms. Rationale: driver sets and KML's restriction are genuine
   condition differences. Cost: form explosion; most of these are cleanly
   expressed as form parameters/conditions (driver sets depend on whether `b` is
   present; KML 2-D is a condition on the same semantic problem). Reserve
   splitting only if the schema cannot carry conditional cells/parameters.

Also decide whether standard read-only should be one form across Faer/CPU/CUDA
(keeping the `uplo` parameter) — recommended — or split by device driver
(`ev`, `evd`, `syevd`, Faer `self_adjoint_eigen`); splitting by driver is
rejected because driver is an implementation route and, for CPU builder, a
runtime option rather than a distinct semantic problem.

---

## 3. Form × concrete-device record matrix

Legend: **Y** = implemented; **C** = conditional (condition in cell); **—** =
not implemented; **n/a** = not applicable (non-compute device). Route tags are
defined below. `CPU BLAS†` = OpenBLAS, MKL, BLIS, AOCL, Accelerate (identical
source-level behavior; verification differs, §4). KML is separate because its
`eigvalsh` is specialized. Matrix is based on source/test review; unverified
runtime cells are called out in §4.

### `eigh`

| Form | Serial | Faer | CPU BLAS† | KML | CUDA | HIP | CpuRayon / Pinned |
|---|---|---|---|---|---|---|---|
| `standard.read` | — | Y (FAER-E) | Y (CPU-E) | Y (CPU-E shared auto) | Y (GPU-E) | Y (GPU-E) | n/a |
| `standard.mut` | — | — | Y (CPU-E; writes back) | Y | Y | Y | n/a |
| `standard.owned` | — | Y (FAER-E; fresh outputs) | Y (CPU-E; eigenvectors in consumed tensor) | Y | Y (reused tensor) | Y (reused tensor) | n/a |
| `generalized.read` | — | Y (FAER-E) | Y (CPU-E) | Y | Y (GPU-E; gate) | Y (GPU-E; gate) | n/a |
| `builder` | — | — | Y (CPU-E) | Y | Y (GPU-E; only evd/gvd) | Y (GPU-E; only evd/gvd) | n/a |

### `eigvalsh`

| Form | Serial | Faer | CPU BLAS† | KML | CUDA | HIP | CpuRayon / Pinned |
|---|---|---|---|---|---|---|---|
| `standard.read` | — | Y (FAER-V) | Y (CPU-V) | **C: 2-D only** (KML-V) | Y (GPU-V) | Y (GPU-V) | n/a |
| `standard.mut` | — | — | Y (CPU-V; scratch) | **C: 2-D only** (KML-V; scratch) | Y (GPU-V; scratch) | Y (GPU-V; scratch) | n/a |
| `standard.owned` | — | Y (FAER-V; consumes, fresh values) | Y (CPU-V; scratch) | **C: 2-D only** (KML-V; scratch) | Y (GPU-V; scratch) | Y (GPU-V; scratch) | n/a |
| `generalized.read` | — | — | Y (CPU-V) | **C: 2-D only** (KML-V; bad `eig_type` → `InvalidLayout`) | Y (GPU-V; gate) | Y (GPU-V; gate) | n/a |
| `builder` | — | — | Y (CPU-V) | Y (KML-V; 2-D by type) | Y (GPU-V; only evd/gvd) | Y (GPU-V; only evd/gvd) | n/a |

### Routes

- **CPU-E** (`eigh`, CPU BLAS): `eigh` n-D standard = `blas_impl_eigh_f`
  (`rstsr-linalg-traits/src/blas_impl/eigh.rs:17-54`); n-D generalized =
  `blas_impl_eigh_generalized_f` (`:56-120`); read impls `:127-172`;
  mutable/owned `:172-217`; generalized tuples `:220-292`; builder `:297-323`.
  Per-slice driver dispatch in `ref_impl_blas.rs:110-163` → `SYEVD`/`SYEV`
  (standard, default `evd`) or `SYGVD`/`SYGV` (generalized, default `gvd`).
- **CPU-V** (`eigvalsh`, CPU BLAS): `blas_impl_eigvalsh_f` /
  `blas_impl_eigvalsh_generalized_f` + impls/builder in
  `rstsr-linalg-traits/src/blas_impl/eigvalsh.rs:8-316`; same
  `ref_impl_blas.rs:110-163` with `eigvals_only=true`. `LapackDriverAPI<T>`
  requires `SYEV/SYEVD/SYGV/SYGVD` (`rstsr-blas-traits/src/trait_def.rs:105-108`).
  All six CPU BLAS crates carry identical
  `driver_impl/lapack/eigh/{syev,syevd,sygv,sygvd}.rs` (same contents/line
  counts verified across crates).
- **FAER-E**: standard `faer_impl_standard_eigh_f` + `self_adjoint_eigen`
  (`rstsr-linalg-traits/src/faer_impl/eigh.rs:13-72`); generalized validates
  `itype 1..=3` + `same_device`, mirrors the selected triangle of `a`, takes real
  diagonal, Cholesky-factors `b`, transforms and back-transforms (`:80-243`);
  impls `:248-366` (standard read/owned, generalized read-only).
- **FAER-V**: `faer_impl_eigvalsh_f` + `self_adjoint_eigenvalues`
  (`rstsr-linalg-traits/src/faer_impl/eigvalsh.rs:9-53`); standard read/owned
  impls `:61-111`; no generalized/builder.
- **KML-V**: specialized 2-D path
  `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs`: standard read
  `:8-53` (2-D assert `:23`), mutable/owned `:55-100` (assert `:70`),
  generalized `:106-179` (asserts `:123-125`, `eig_type` error is
  `InvalidLayout`), builder `:185-211` (delegates to CPU
  `ref_impl_eigh_simple_f`). KML `eigh` uses the shared auto template.
- **GPU-E / GPU-V** (CUDA and HIP share source): entries
  `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:31-327` and
  `eigvalsh.rs:29-318`; dispatcher/ref impls
  `.../linalg/ref_impl_blas.rs:268-345`. Standard route =
  `linalg/lapack_eigh/syevd.rs` → `driver_impl/cusolver/eigh/xsyevd.rs`
  (generic `cusolverDnXsyevd`). Generalized route =
  `linalg/lapack_eigh/sygvd.rs` → `driver_impl/cusolver/eigh/sygvd.rs:397-405`:
  generic `XSygvd` if `sygvd_available()` (`cusolver_wrap/x_symbol.rs:290-298`,
  CUDA 13.2+ or loaded library), else typed legacy `?sygvd`/`?hegvd` per scalar;
  `RSTSR_CUDA_GATE`/`RSTSR_HIP_GATE` pins the route
  (`cusolver_wrap/route.rs:20-59`). `eigvalsh` uses the same eigensolver
  builders with `jobz='N'`.
- **Non-compute rows**: no `EighAPI`/`EigvalshAPI` impls outside the files
  listed above (trait impl inventory checked).

### Conditions, refusals, behavior-changing caveats

**Common tuple forms**

- 2-D is the minimum for tuple forms; stacks of ≥2-D are accepted by all Y
  tuple cells. Matrix axes follow the device default order: last two axes under
  RowMajor, first two under ColMajor (`StackLayout::new(..., 2, order)` in CPU
  path; same convention in Faer/CUDA). Fewer than 2-D or non-square matrix axes
  → `InvalidLayout`.
- Generalized: `a`/`b` must share matrix shape, share the device, and have
  broadcastable batch shapes; errors are `InvalidLayout` or `DeviceMismatch`
  (Faer `faer_impl/eigh.rs:80-102`; CPU `blas_impl/eigh.rs:70-98`). `b` must be
  positive definite.
- `uplo`: omitted = `Lower` under RowMajor, `Upper` under ColMajor (CPU
  `blas_impl/eigh.rs:162-168`, `:287-291`; Faer `faer_impl/eigh.rs:142-145`;
  CUDA `func_impl/eigh.rs:161-164`).
- `eig_type`: generalized only, default `1`; tuple forms validate `1..=3`
  (`InvalidValue`), **except KML `eigvalsh` generalized tuple forms →
  `InvalidLayout`**
  (`crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:123-125`). Builder
  forms forward `eig_type` to the backend/driver; out-of-range becomes a driver
  `InvalidValue` (CPU doc_draft test
  `rstsr-linalg-traits/tests/doc_draft/eigh.rs:333-337`; CUDA/HIP flag
  conversion). KML's builder bypasses the KML tuple `InvalidLayout` check and
  reports through the driver (`InvalidValue`).
- Failure mapping: CPU LAPACK maps non-PD/nonconvergence/illegal arguments to
  `InvalidValue` (`rstsr-blas-traits/src/util/util_error.rs:15-33`); Faer maps
  Cholesky/eigensolver failures to `FaerError`
  (`faer_impl/eigh.rs:174-176,197-199`; `eigvalsh.rs:30-31`). CUDA/HIP default:
  NaN-fill failed slice(s) + record in stream poison slot, no wait; with
  `linalg_check_info=true`: D2H info check → `InvalidValue`
  (`crates-device/rstsr-cuda/src/linalg/info.rs:14-26,71-106`;
  `flags.rs:51-59`; `linalg/poison.rs:89,107,127`). Accepted docs:
  `eigh.md:323-340`.

**Ownership / scratch**

- `eigh.standard.read`: inputs untouched; fresh outputs
  (CPU/CUDA/HIP/Faer).
- `eigh.standard.mut` / `standard.owned` on CPU BLAS/CUDA/HIP: eigenvectors
  returned in the input's storage; in-order mutable overwritten in place;
  off-order mutable uses a contiguous work buffer then writes back
  (`rstsr-linalg-traits/src/blas_impl/eigh.rs:17-54`; tests
  `func_f64/eigh.rs:58-100`, `tests/doc_draft/eigh.rs:371-409`). On Faer
  `standard.owned` returns **fresh** outputs; Faer has no mutable impl.
- `eigvalsh.standard.mut` / `standard.owned` on CPU BLAS/CUDA/HIP: `a` is
  scratch; the CPU helper explicitly says LAPACK may leave it untouched when
  only eigenvalues are requested
  (`rstsr-linalg-traits/src/blas_impl/eigvalsh.rs:8-17`); do not promise either
  preservation or destruction. Faer `standard.owned` consumes and returns fresh
  eigenvalues; no Faer mutable form.
- Generalized tuple forms: read-only only on every device; inputs untouched;
  results fresh. Mutable/owned generalized operands exist **only through the
  builder**.
- Builder: `a` read-only → fresh eigenvectors; `a` mutable → eigenvectors
  written into `a` (off-order layout written back). Mutable `b` generalized →
  overwritten with Cholesky factor when layout matches device order; off-order
  mutable `b` uses a work copy and stays untouched (verified by
  `tests/doc_draft/eigh.rs:340-369`). Builder operands cannot be owned
  `Tensor`s; pass `.view()` or `.view_mut()`.

**Builder drivers / refusals**

- CPU BLAS (including KML builder): standard accepts `"ev"`/`"evd"` (default
  `evd`); generalized accepts `"gv"`/`"gvd"` (default `gvd`); other names →
  `InvalidValue` (`rstsr-linalg-traits/src/ref_impl_blas.rs:121-163`).
- CUDA/HIP: standard accepts **only `"evd"`** (default `evd`); generalized
  **only `"gvd"`** (default `gvd`); `"ev"`/`"gv"`/other → `InvalidValue`
  (`linalg/ref_impl_blas.rs:277-331`; `linalg/doc.md:564-581`).
- `subset_by_index`/`subset_by_value`: accepted by builder, always
  `UnImplemented` at runtime on every builder device (no driver computes a
  subset; `ref_impl_blas.rs:124-129,310-315`; CUDA same).
- `eigh` builder with `eigvals_only=true` → `InvalidValue`; `eigvalsh` builder
  with `eigvals_only=false` → `InvalidValue` (CPU `blas_impl/eigh.rs:303-307`,
  `eigvalsh.rs:294-298`; CUDA `func_impl/eigh.rs:308-312`,
  `eigvalsh.rs:299-303`).
- Builder operands 2-D by type; tuple forms are n-D; KML `eigvalsh` tuple forms
  are additionally runtime-asserted 2-D.

**Device-specific**

- **KML `eigh`**: shared auto template → n-D standard and generalized; **only
  `eigvalsh` is 2-D-limited**. Do not generalize the 2-D restriction to KML
  `eigh`.
- **CUDA standard eigh/eigvalsh**: always generic `cusolverDnXsyevd` (no legacy
  fallback in this path). **CUDA generalized**: generic `Xsygvd` when available,
  else typed legacy; `cusolver_xsygvd` is set from CUDA 13.2+ in
  `crates-device/rstsr-cuda/build.rs:56-61`.
- **HIP**: `rstsr-hip/build.rs:10-12` disables generic X-symbols; `sygvd` generic
  Xsygvd is not built for HIP, so generalized goes through the typed route. HIP
  canonicalization: complex `a` packed diagonal imaginary part is zeroed on the
  device before standard `Xsyevd`
  (`driver_impl/cusolver/eigh/xsyevd.rs:80-88`) and before typed generalized
  `sygvd` (`driver_impl/cusolver/eigh/sygvd.rs:305-312`), never on `b`; generic
  `xsygvd` has no zeroing call (`xsygvd.rs:30-130`). HIP `dynamic-linking` final
  linking currently fails and is outside the validated matrix
  (`crates-device/rstsr-hip/support.md:66-70`).
- **Faer complex diagonal**: standard `eigh`/`eigvalsh` do not canonicalize the
  diagonal; c64 tests zero the diagonal before calling
  (`rstsr-linalg-traits/tests/test_faer_func/func_c64.rs:52-55,73-76`).
  Generalized Faer mirrors the selected `a` triangle and takes the real
  diagonal (`faer_impl/eigh.rs:154-170`). CUDA standard/generalized has no
  uniform diagonal-canonicalization claim
  (`rstsr-linalg-traits/src/docs/eigh.md:278-284`).

---

## 4. Verification evidence

**No run was executed in this scout.** The levels below describe checked-in
workflows/tests at HEAD. CHARTER vocabulary: `runtime-CI`, `runtime-manual`,
`host-CI-only`, `compile-only`, `not verified` ([traj] `CHARTER.md:86-89`).

| Device | Verification level (this slice) | CI wiring / command | Gaps / what not to infer |
|---|---|---|---|
| **Faer** | `runtime-CI` (T1) | `tier1-linalg-traits.yml:50-55`; `tier1-facade.yml:28-34`; `tier1-core` Faer entry | No GPU/other-device implication; tests not executed here |
| **OpenBLAS** | `runtime-CI` (T1 x86; T2 arm/macOS context-gated) | `tier1-openblas.yml:53-55` (OpenMP) and pthread job; `tier2-openblas-arm.yml:21-124`; doc_draft/doctests via `tier1-linalg-traits.yml` | No MKL/BLIS/AOCL/KML implication; tests not executed here |
| **Accelerate** | `runtime-CI` **context-gated** (T2) | `tier2-accelerate.yml:12-39,41-63,65-87` (macOS 15 arm64, LP64/ILP64/dyload; push main or PR `ci:full`) | No run captured; `rstsr-agents/rules/testing.md:81-94` does **not** list this workflow; do not treat as T1 |
| **MKL, BLIS, AOCL** | **not verified** (T4 manual channel) | No workflow; shared tests exist (`tests_linalg_func`) but no CI | Source-reviewed only; no dated/commit/command records |
| **KML** | **not verified** (T4 manual); source-reviewed | No workflow; shared tests + `GENERALIZED_ND_EIGVALSH=false`; specialized `eigvalsh` | Source/test mismatch on n-D standard `eigvalsh` (§5) |
| **CUDA** | `host-CI-only` | `tier3-cuda.yml:1-26,46-73` (host tests, doctests compile, hardware suite `--no-run`, facade wiring); hardware tests exist | No GPU runner; hardware runs are manual and unrecorded; not runtime-CI |
| **HIP** | `host-CI-only` | `tier3-hip.yml:1-35,54-76` (host tests, doctests compile, hardware suite `--no-run`, facade cfg/packaging) | Hardware evidence is prose only (`support.md:23-31`), no date/commit/command; not runtime-CI |
| **Serial** | eigh/eigvalsh **not implemented**; no linalg evidence | Core T1 covers other ops | No claim for this slice |
| **CpuRayon / Pinned** | `not applicable` | — | Non-compute |

### Faer — exact current tests (T1)

- **Doctests:** examples in `rstsr-linalg-traits/src/docs/eigh.md:88-258` and
  `eigvalsh.md:88-207` (included via `include_str!` at `traits_def.rs:150,152`),
  run by `cargo test -p rstsr-linalg-traits --doc --release --features faer --
  --test-threads=1` (`tier1-linalg-traits.yml:54-55`). Examples include Faer
  and OpenBLAS device usage.
- **`doc_draft` Faer tests** (`tests/doc_draft/eigh.rs`):
  `doc_eigh_standard_default_faer:36`, `doc_eigh_uplo_faer:65`,
  `doc_eigh_stack_orders_faer:88`, `doc_eigh_generalized_faer:116`,
  `doc_eigh_generalized_complex_diagonal_faer:166`,
  `doc_eigh_generalized_batch_faer:213`; plus `tests/doc_draft/eigvalsh.rs`:
  `doc_eigvalsh_standard_faer:16`, `doc_eigvalsh_stack_orders_faer:48`. Cover
  standard read/owned, triangle selection, row/col stack order, generalized
  itypes 1/2/3, complex diagonal mirroring, batch broadcast and non-broadcast
  `InvalidLayout`, `eigvalsh` standard/owned/triangle.
- **Faer integration tests** (`tests/mod.rs:1` → `test_faer_func`):
  `func_f64.rs:65-90` (`test_eigh`, `test_eigvalsh`), `:571-643`
  (`test_generalized_eigh_nd`, `test_generalized_eigh_nd_colmajor`);
  `func_c64.rs:48-90` (`test_eigh`, `test_eigvalsh`, with diagonal zeroing),
  `:399-450` (`test_generalized_eigh`, all itypes/triangles).
- **Facade:** `rstsr/tests/cheatsheet_linalg.rs:28-46,90-99`
  (`eigh_standard`, `eigvalsh_standard`, `eigh_generalized`), run by
  `tier1-facade.yml:33-34` (defaults include `faer`).
- **Not covered on Faer:** standard mutable form (not implemented), builder
  (not implemented), generalized `eigvalsh` (not implemented), generalized
  mutable/owned (not implemented). Faer tests do not zero diagonals for
  standard c64; that supports the "no uniform diagonal canonicalization"
  caveat, not a claim that arbitrary non-Hermitian input works.

### OpenBLAS — exact current tests (T1/T2)

- **T1 device conformance:** `crates-device/rstsr-openblas/tests/tests_linalg_func.rs`
  (shared modules; `GENERALIZED_ND_EIGVALSH=true`), run in
  `tier1-openblas.yml:53-55` (`RSTSR_DEV=1 cargo test -p rstsr-openblas
  --release --features="openmp linalg" -- --test-threads=1`) and the pthread
  job.
  - `func_f64/eigh.rs`: `test_eigh:6-35` (standard/generalized fingerprints,
    mutable write-back), `test_eigh_subset_refused:38-56`, `test_eigh_nd:58-100`,
    `test_eigh_nd_col_major:103-129`, `test_eigh_nd_generalized:132-...`.
  - `func_f64/eigvalsh.rs:4-162`: standard fingerprint (default/upper/generalized
    itype 3, mutable), n-D row/col, generalized n-D with broadcast and itype 3.
  - `func_c64/eigh.rs:4-36`, `func_c64/eigvalsh.rs:4-31`,
    `func_c64/generalized_eigh.rs:4-47` (all itypes/triangles; standard 1024,
    generalized 128 leading blocks).
- **OpenBLAS builder/ownership/scratch/refusals via `doc_draft`** (same
  `tier1-linalg-traits` command; dev-dep `rstsr` enables `linalg, faer, openblas`,
  `rstsr-linalg-traits/Cargo.toml:24`):
  - `tests/doc_draft/eigh.rs`: `doc_eigh_builder_openblas:236`,
    `doc_eigh_builder_scratch_openblas:341`,
    `doc_eigh_ownership_openblas:372`, `doc_eigh_refusals_openblas:412`.
  - `tests/doc_draft/eigvalsh.rs`: `doc_eigvalsh_generalized_openblas:72`,
    `doc_eigvalsh_builder_openblas:96`,
    `doc_eigvalsh_scratch_openblas:146`,
    `doc_eigvalsh_refusals_openblas:169`.
  - Doctest examples in `docs/eigh.md`/`eigvalsh.md` also exercise OpenBLAS
    builder/generalized examples.
- **T2:** `tier2-openblas-arm.yml` runs the same conformance suite on Linux
  arm64 (`OPENBLAS_CORETYPE=ARMV8`) and macOS 15 arm64, default branch only /
  PR `ci:full`.

### Other devices' test assets (existing, but not runtime-CI evidence)

- **Accelerate:** T2 runs `cargo test -p rstsr-accelerate --release --features
  linalg -- --test-threads=1` (and ILP64/dyload variants); same shared test
  module. Workflow presence + tests are evidence of wiring, not a recorded run.
- **MKL/BLIS/AOCL/KML:** each has `tests/tests_linalg_func.rs` wired to shared
  tests (`GENERALIZED_ND_EIGVALSH=true` except KML `false`). No workflows.
  KML's README/test flag only documents the n-D generalized skip
  (`crates-device/rstsr-kml/tests/README.md:27-33`;
  `tests/tests_linalg_func.rs:1-5`).
- **CUDA/HIP:** shared conformance entries `tests/entry_linalg_cuda.rs:10-14`
  and `tests/entry_linalg_hip.rs:10-15`; CUDA development entry
  `tests/entry_develop/test_linalg_entries.rs:496-905`; HIP c32 manifest
  `tests/entry_develop/test_eigh_manifest.rs:3-6,43-103`. Hardware commands:
  `crates-device/rstsr-cuda/tests/README.md:400-415`;
  `crates-device/rstsr-hip/tests/README.md:34-47`. T3 compiles the hardware
  suite but does not run it (`tier3-cuda.yml:68-69`; `tier3-hip.yml:68-70`).
  The CUDA README says conformance cells include eigh/eigvalsh and that CI has
  no GPU runner (`crates-device/rstsr-cuda/tests/README.md:146-165,411-414`).

**CI tier backing ([traj] `G1-BASELINE.md` §7; `rstsr-agents/rules/testing.md:78-94`).**
Tier 1 runs every PR + push `main`; Tier 2 runs push `main` + PR label
`ci:full` (Accelerate/OpenBLAS-arm); Tier 3 CUDA/HIP runs every PR but is
host-only/compile-only; T4 MKL/BLIS/AOCL/KML is manual.

---

## 5. Ambiguities / semantic review needed / do NOT publish

1. **KML standard n-D `eigvalsh` source/test mismatch (unresolved).** KML source
   asserts `ndim()==2` for all `eigvalsh` tuple forms
   (`linalg_spec_impl/eigvalsh.rs:23,70,123-125`), and accepted G3b docs say KML
   `eigvalsh` is 2-D only (`eigvalsh.md:16-18`). But the KML test flag only skips
   n-D **generalized** `eigvalsh`; the shared `test_eigvalsh_nd`
   (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigvalsh.rs:31-68`)
   and `_nd_col_major` (`:71-96`) are not skipped and exercise 3-D standard
   calls. Whether KML's suite currently fails/skips elsewhere is not established
   (no KML run available/executed). **Mark KML `eigvalsh` tuple forms
   `conditional: 2-D only` (source-reviewed; KML runtime unverified); do not
   claim KML n-D standard `eigvalsh` or KML test pass.**
2. **HIP complex-diagonal guarantee is route-scoped, not universal.**
   `eigvalsh.md`/`eigh.md` generic wording says HIP zeroes before "standard and
   generalized solves"; HIP's own support/test docs say "standard `Xsyevd` and
   **typed** generalized `sygvd`" (`crates-device/rstsr-hip/support.md:280-293`;
   `tests/README.md:202-218`). Source zeroing exists in `xsyevd.rs:80-88` and
   `sygvd.rs:305-312`, **not** in `xsygvd.rs`; HIP build disables generic
   Xsygvd (`rstsr-hip/build.rs:10-12`). If a future hipSOLVER exports generic
   Xsygvd, the canonicalization would be skipped. Decide whether to qualify docs
   to the typed route and/or add canonicalization before enabling generic HIP.
3. **`eigvalsh` builder and `driver`.** `EighArgs` always carries `driver`, and
   both families validate it: CPU accepts `ev/evd`, `gv/gvd`; CUDA/HIP only
   `evd`/`gvd`. CUDA `linalg/doc.md:578-581` says "`eigvalsh` takes no driver
   name: it asks the same two builders for eigenvalues only", which is
   misleading because `eigvalsh(EighArgs…)` still validates `driver`. Accepted
   `eigvalsh.md:237-239` is correct. Review the CUDA wording; ledger should say
   `driver` applies to the builder for both `eigh` and `eigvalsh`.
4. **Accelerate verification status.** T2 workflow exists and runs the linalg
   test crate, but `rules/testing.md:81-94` omits `tier2-accelerate.yml`; G1
   classifies it `runtime-CI`, context-gated, and flags the policy omission.
   For the ledger, either (a) mark `runtime-CI` context-gated with CI-wiring
   evidence and a note on the policy gap, or (b) keep it `not verified` until a
   recorded run exists. Do not present it as T1 or as OpenBLAS-equivalent
   evidence.
5. **Standard complex diagonal canonicalization.** CPU LAPACK's "ignores
   imaginary diagonal" claim was not independently re-verified against netlib
   LAPACK in this scout; it rests on accepted G3b/G1 and test fixtures. Faer
   standard does **not** canonicalize (c64 tests zero the diagonal first,
   `func_c64.rs:52-55,73-76`); CUDA has no uniform claim; HIP canonicalizes only
   on its current routes. Do not publish a uniform diagonal guarantee; advise
   exactly Hermitian input in the ledger contract.
6. **Faer owned standard output storage.** On Faer, owned `a` is consumed but
   outputs are fresh; on CPU BLAS/CUDA/HIP, owned `a` becomes the eigenvector
   output. If `standard.owned` is one form, its caller meaning must say output
   storage is device-defined. Decide whether that caveat lives in the form
   contract or in a per-device condition; do not claim input/output aliasing
   uniformly.
7. **`eigvalsh` mutable scratch wording.** Caller must treat mutable/owned `a`
   as scratch; however CPU source notes LAPACK may leave it untouched when only
   eigenvalues are requested (`blas_impl/eigvalsh.rs:8-17`). Do not claim
   guaranteed destruction or guaranteed preservation.
8. **Device aliases and non-backends.** Do not register `DeviceCpu` or
   `DeviceBLAS` as concrete devices; `DeviceBLAS` disappears when multiple CPU
   BLAS features are enabled, and `DeviceCpu` resolves to `DeviceFaer` whenever
   `faer_as_default` is on. `DeviceCpuRayon` is public but not a compute device;
   `DeviceCudaPinned`/`DeviceHipPinned` are transfer endpoints. `DeviceHip` is
   the public name for the HIP crate's concrete type (shared struct alias),
   distinct from `rstsr_cuda::DeviceCuda`; register it as the HIP row.
9. **Error-kind details worth an explicit decision.** Faer failures are
   `FaerError`, CPU LAPACK failures `InvalidValue`, CUDA/HIP default poison/NaN
   vs `InvalidValue` under `linalg_check_info`; KML generalized `eig_type` tuple
   error is `InvalidLayout` while its builder reports through the driver
   (`InvalidValue`). Do not flatten these into a single "InvalidValue on
   failure" claim.
10. **Stale references in earlier evidence packs.** Some line ranges in [traj]
    `G3C-FACADE-FACTS.md` no longer match HEAD (e.g., Faer `eigvalsh` impls are
    now `:55-111`; CUDA `func_impl` ranges moved). Use the ranges in this pack,
    which were checked against current source.
11. **Trait inventory is not semantic proof.** `EighAPI`/`EigvalshAPI` impl
    presence in device crates is dispatch evidence only; it does not establish
    runtime behavior, KML test outcome, or CUDA/HIP hardware support ([traj]
    `CHARTER.md:152-160`). CUDA/HIP manual evidence lacks required
    date/commit/command fields and must not be published as runtime support
    facts.

### Suggested ledger treatment for the pilot

- Publish only T1-verified Faer/OpenBLAS cells as `implemented` with runtime-CI
  evidence.
- Mark KML `eigvalsh` tuple cells `conditional` (2-D only) and source-reviewed.
- Mark Accelerate as context-gated T2 or unverified per the review decision;
  never T1.
- Mark MKL/BLIS/AOCL/KML `not verified`; mark CUDA/HIP `implemented` at source
  level with `host-CI-only` verification and no runtime-support claim.
- Mark non-compute rows `not applicable`.
- Keep KML n-D standard `eigvalsh`, HIP/CUDA diagonal/gate nuances, the
  `eigvalsh` builder driver wording, and the owned-output-storage granularity as
  explicit open decisions rather than overclaiming.

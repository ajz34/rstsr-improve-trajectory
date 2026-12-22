# G3c facade-docs scout — bounded fact pack

**Prepared for:** G3c docs-revamp work on `rstsr/src/docs/cheatsheet_linalg.md` and `rstsr/src/docs/array_api_standard_extension.md`.
**Scope/method:** Read-only inspection of the current `rstsr` tree at `/home/a/rstsr_pack/rstsr` (branch `261217/docs-revamp`, HEAD `e3827d62`): the two target pages, current linalg trait impls/overloads, shared CPU/GPU linalg templates, tests, and accepted linalg docs. No files in the repository were edited, and no build, doctest, or test was run. Availability below is **source-level** (trait impls and callable overloads present in the current tree), not runtime verification. All repo-relative paths below are relative to `/home/a/rstsr_pack/rstsr`.

## Terminology and canonical phrasing

- **CPU BLAS devices** = `DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`.
- **CUDA/HIP** = `DeviceCuda`, `DeviceHip`.
- **Faer** = `DeviceFaer`.
- Canonical accepted wording already exists in the current linalg docs:
  - `rstsr-linalg-traits/src/docs/eigh.md:16-19,47-57,230-232`
  - `rstsr-linalg-traits/src/docs/eigvalsh.md:10-18,169-181`
  - `rstsr-linalg-traits/src/traits_def.rs:432-433` (“The `eigh` and `eigvalsh` dispatch accepts this record on CPU BLAS devices and CUDA/HIP; the Faer device provides no builder form.”)
- `rstsr-linalg-traits/src/docs/` contains only `eigh.md` and `eigvalsh.md`; there is no `eig.md`/`eigvals.md`/`svd.md`. The two target facade pages are currently the main prose carrying `eig`/`eigvals` and builder availability.
- The target pages are the remaining stale users of blanket “BLAS-only” wording; the accepted docs use “CPU BLAS devices and CUDA/HIP” / “CPU BLAS devices only” / “not Faer”.

---

## 1. Verified availability (source-level)

### Group evidence

- **Faer module set:** `rstsr-linalg-traits/src/faer_impl/mod.rs:1-18` — modules are `batch`, `cholesky`, `det`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `inv`, `matrix_power`, `matrix_rank`, `norm`, `pinv`, `qr`, `slogdet`, `solve_general`, `solve_triangular`, `svd`, `svdvals`. No `solve_symmetric`, `lu*`, `ldl`, `cho_*`, `lstsq`, `schur`, or matrix-function modules.
- **CPU BLAS module set:** `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:1-37`; MKL, BLIS, AOCL, and Accelerate copies are byte-identical (`diff -q` clean). KML is `crates-device/rstsr-kml/src/linalg_auto_impl/mod.rs:1-36`, which omits `eigvalsh` and supplies it through `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs` (wired at `crates-device/rstsr-kml/src/linalg_spec_impl/mod.rs:1`).
- **CUDA/HIP 25-entry set:** `crates-device/rstsr-cuda/src/lib.rs:191`; `crates-device/rstsr-cuda/src/linalg/doc.md:481-490`; `crates-device/rstsr-cuda/src/linalg/func_impl/mod.rs:1-28`. The HIP tree is identical (`crates-device/rstsr-hip/src/linalg/func_impl/mod.rs:1-28`; `diff -rq` of the two `func_impl` directories is clean), and `crates-device/rstsr-hip/support.md:187-189` records the same 25 current entries.
- **CUDA/HIP absence of CPU-only entries:** `crates-device/rstsr-cuda/src/lib.rs:221-224` (“the `rt::linalg` surface beyond the twenty-five entries above (`schur`, `lstsq`, the matrix functions): not translated yet”). Neither `func_impl/mod.rs` contains `schur`, `lstsq`, or matrix-function modules, and searches for `LstsqAPI`, `SchurAPI`, `SqrtmAPI`, `LogmAPI`, `FunmAPI`, `FractionalMatrixPowerAPI`, `ExpmAPI`, `CosmAPI`, `SinmAPI`, `TanmAPI`, `CoshmAPI`, `SinhmAPI`, and `TanhmAPI` in `crates-device/rstsr-cuda/src` and `crates-device/rstsr-hip/src` return no impls.

### Non-eigen entries and builders

| Entry family | Faer | CPU BLAS | CUDA/HIP | Notes |
|---|---|---|---|---|
| `cholesky`, `qr`, `svd`, `svdvals`, `solve_general`, `solve_triangular`, `inv`, `pinv`, `det`, `slogdet`, `matrix_power`, `matrix_rank`, `matrix_norm`, `vector_norm` | Y | Y | Y | All are present in the three module sets above. |
| `solve_symmetric`, `lu`, `lu_factor`, `lu_solve`, `ldl`, `cho_factor`, `cho_solve` | — | Y | Y | Absent from the Faer module set; present in the CPU auto list and both GPU `func_impl` lists. See §2 for HIP/CUDA dtype and failure-policy limits. |
| `lstsq` | — | Y | — | CPU auto list includes `lstsq`; CUDA/HIP absent per above. No `DeviceFaer` impl. |
| `schur` | — | Y | — | CPU auto list; CUDA/HIP absent per above. |
| `sqrtm`, `logm`, `funm`, `fractional_matrix_power`, `expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm` | — | Y | — | CPU auto list; CUDA/HIP `func_impl/mod.rs` lacks all and `lib.rs:221-224` declares them untranslated. |
| `EighArgs` / `SVDArgs` builders | — | Y | Y | `EighArgs` for `eigh`/`eigvalsh`: `rstsr-linalg-traits/src/blas_impl/eigh.rs:297-324`, `blas_impl/eigvalsh.rs:288-314`; CUDA/HIP `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:303-324`, `eigvalsh.rs:294-320`. `SVDArgs` for `svd`/`svdvals`: `rstsr-linalg-traits/src/blas_impl/svd.rs:123-153`, `blas_impl/svdvals.rs:81-110`; CUDA/HIP `func_impl/svd.rs:129-156`, `svdvals.rs:87-112`. No `EighArgs`/`SVDArgs` impls in `rstsr-linalg-traits/src/faer_impl/` (no matches for either type); Faer SVD impls are only `faer_impl/svd.rs:79-115` and `faer_impl/svdvals.rs:44-55`. |

### Eigenproblem overloads

| Caller-facing form | Faer | CPU BLAS | CUDA/HIP | Evidence / caveats |
|---|---|---|---|---|
| `eigh(a)`, `eigh((a, uplo))` | Y | Y | Y | Faer `rstsr-linalg-traits/src/faer_impl/eigh.rs:248-310`; CPU `blas_impl/eigh.rs:132-217`; CUDA/HIP `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:145-225`; accepted `docs/eigh.md:224-232`. |
| `eigh((a, b))`, `(a, b, uplo)`, `(a, b, uplo, eig_type)` | Y | Y | Y | Faer generalized helper/impls `faer_impl/eigh.rs:74-124,311-360`; CPU `blas_impl/eigh.rs:227-293`; CUDA/HIP `func_impl/eigh.rs:236-299`; accepted `docs/eigh.md:3-19,47-57,226-229`. |
| `eigh(EighArgs)` | — | Y | Y | 2-D operands only; accepted `docs/eigh.md:230-232`, `traits_def.rs:402-435,471-498`; OpenBLAS builder tests `rstsr-linalg-traits/tests/doc_draft/eigh.rs:235-275`. |
| `eigvalsh(a)`, `(a, uplo)` | Y | Y (**KML 2-D only**) | Y | Faer `faer_impl/eigvalsh.rs:61-115`; CPU `blas_impl/eigvalsh.rs:127-209`; CUDA/HIP `func_impl/eigvalsh.rs:140-217`; KML `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:21-24,68-71`. |
| `eigvalsh((a, b))`, `(a, b, uplo)`, `(a, b, uplo, eig_type)` | — | Y (**KML 2-D only**) | Y | Accepted `docs/eigvalsh.md:14-18,173-181`; CPU `blas_impl/eigvalsh.rs:219-285`; CUDA/HIP `func_impl/eigvalsh.rs:228-291`; KML `linalg_spec_impl/eigvalsh.rs:121-125`. |
| `eigvalsh(EighArgs)` (`eigvals_only(true)`) | — | Y (**KML 2-D only**) | Y | Accepted `docs/eigvalsh.md:179-181`; CPU `blas_impl/eigvalsh.rs:288-314`; CUDA/HIP `func_impl/eigvalsh.rs:294-320`; KML `linalg_spec_impl/eigvalsh.rs:185-211`. |
| `eig(a)`, `eigvals(a)` standard bare | Y (right eigenvectors only) | Y | Y (runtime `Xgeev` gate) | Faer `faer_impl/eig.rs:1-16,107-123`, `faer_impl/eigvals.rs:1-6,57-69`; CPU `blas_impl/eig.rs:147-255`, `blas_impl/eigvals.rs:60-97`; CUDA/HIP `func_impl/eig.rs:111-225`, `func_impl/eigvals.rs:39-76`; `cuda/src/linalg/doc.md:585-590`. |
| `eig((a, EigSide::Right))`, `eig((a, EigSide::None))`, `eig((a, Homogeneous))`, `eig((a, EigSide, Homogeneous))`, `eigvals((a, Homogeneous))` (standard problem) | — | Y | Y | CPU `blas_impl/eig.rs:82-255`, `blas_impl/eigvals.rs:60-97`; CUDA/HIP same overloads `func_impl/eig.rs:46-225`, `func_impl/eigvals.rs:39-76`; standard `Homogeneous` returns `(alpha, beta)` with `beta = 1` (`cuda/src/linalg/doc.md:589-590`). |
| `eig` with `EigSide::Left`/`Both`, string/`FlagSide` left forms; generalized `eig`/`eigvals`; generalized `Homogeneous` on `eig` | — | Y | — (`UnImplemented`) | CPU `blas_impl/eig.rs:82-137,257-543`, `blas_impl/eigvals.rs:99-172`; CUDA/HIP refusal `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:187-213`, declared forms `func_impl/eig.rs:227-517`, `func_impl/eigvals.rs:78-149`; HIP `support.md:303-307,353-357`; test hooks `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:84-97` and HIP twin `:85-99`. |

---

## 2. Caveats needed for family-level claims to stay accurate

1. **KML `eigvalsh` is 2-D only (standard and generalized).** Source asserts `ndim()==2` for `a` and `b` at `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:21-24,68-71,121-125`; KML auto list omits `eigvalsh` and wires the spec at `linalg_spec_impl/mod.rs:1`. Accepted G3b wording: “`DeviceKML` provides a specialized `eigvalsh` implementation for 2-D inputs only” (`rstsr-linalg-traits/src/docs/eigvalsh.md:17-18`). **Unresolved test discrepancy:** KML’s README/test flag only documents the n-D **generalized** skip (`crates-device/rstsr-kml/tests/README.md:27-33`, `crates-device/rstsr-kml/tests/tests_linalg_func.rs:1-5`, `GENERALIZED_ND_EIGVALSH = false`), while the shared `func_f64/eigvalsh.rs` `test_eigvalsh_nd` (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigvalsh.rs:31-68`) is symlinked into KML and exercises 3-D standard `eigvalsh`. Source says that cell should hit the 2-D assertion; whether KML tests currently skip/fail elsewhere is not established (no tests run). Use the accepted G3b “KML 2-D only” claim in docs.
2. **CUDA/HIP standard `eig`/`eigvals` are runtime-gated on vendor `Xgeev`.** CUDA 12.6 Update 2 / cuSOLVER 11.7 or newer; the default build probes the loaded library, and a `dynamic-linking` build links the symbols only under a CUDA 12.8+ cudarc pin (`crates-device/rstsr-cuda/src/linalg/doc.md:47-54,585-590`). HIP probes the loaded hipSOLVER; HIP `dynamic-linking` refuses standard `eig`/`eigvals` because the generic `Xgeev` declarations are CUDA-gated (`crates-device/rstsr-hip/support.md:294-301,353-357`). Test hooks: `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:92-97`, HIP twin `:93-96`.
3. **HIP `ldl` / `solve_symmetric` refusals.** HIP refuses complex Hermitian `ldl` (`c64`/`c32`), because hipSOLVER lacks `Xhetrf`/`Xhetrs` (`crates-device/rstsr-hip/support.md:350-352`). HIP refuses `solve_symmetric` with a right-hand side for `f64`/`c64`/`c32` (only `f32` solves; f64 factor-only works; complex-symmetric `ldl` remains supported): `crates-device/rstsr-hip/support.md:334-349`, `crates-device/rstsr-hip/tests/README.md:158-182`. HIP also refuses a non-finite value anywhere in a factorization operand via `NONFINITE_FACTORIZATION_REFUSED` (`crates-device/rstsr-hip/tests/README.md:146-157`); out of scope unless failure semantics are discussed.
4. **CUDA complex Hermitian `ldl`/`solve_symmetric` need `Xhetrf`+`Xhetrs`.** Generic `Xhetrf` is CUDA 13.4; older toolkits refuse the complex Hermitian forms (`crates-device/rstsr-cuda/src/linalg/doc.md:56-62`; `crates-device/rstsr-cuda/src/linalg/func_impl/solve_symmetric.rs:17-21`). Real and complex-symmetric forms do not need it.
5. **`cho_factor` non-PD failure differs.** CPU BLAS raises the `POTRF` error (`info = i`) (`rstsr-linalg-traits/src/blas_impl/cho_factor.rs:25-28`); CUDA/HIP NaN-fill the failed slice and record it in the stream poison slot by default, raising only under the `linalg_check_info` flag (`crates-device/rstsr-cuda/src/linalg/func_impl/cho_factor.rs:27-32`). This only matters if the cheatsheet `cho_factor` bullet is broadened to CUDA/HIP.
6. **`matrix_power` failure/in-place differs by family.** CPU BLAS and CUDA/HIP raise an owned or mutable input in place; Faer always returns a fresh output. Singular base + negative exponent: CPU BLAS raises `InvalidValue` from the `GETRF` behind `inv` (in-place input then unspecified) (`rstsr-linalg-traits/src/blas_impl/matrix_power.rs:7-16`); CUDA/HIP default is NaN-fill + poison record, raising `InvalidValue` only with `linalg_check_info` (`crates-device/rstsr-cuda/src/linalg/func_impl/matrix_power.rs:11-25`); Faer returns `inf`/`NaN` entries (`rstsr-linalg-traits/src/faer_impl/matrix_power.rs:1-7`).
7. **SVD driver defaults differ** (relevant only if builder prose mentions the driver): CPU BLAS accepts `gesvd`/`gesdd`, default `gesdd`; CUDA/HIP accept only `gesvd` (default), and asking for `gesdd` returns `UnImplemented` (`rstsr-linalg-traits/src/ref_impl_blas.rs:2014-2046`; `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:816-844`; `crates-device/rstsr-cuda/src/linalg/doc.md:545-552`). CUDA/HIP also consume `SVDArgs::full_matrices`: `svd` requires `Some(...)` (builder default `Some(true)`), `svdvals` requires `None` (`rstsr-linalg-traits/src/blas_impl/svd.rs:140-152`, `blas_impl/svdvals.rs:98-108`; `traits_def.rs:863-877`).
8. **`matrix_norm`/`matrix_rank`/`matrix_power` are on all three families**, but the SVD-based orders and rank run `GESDD` on CPU BLAS (`rstsr-linalg-traits/src/blas_impl/norm.rs:1-14`, `blas_impl/matrix_rank.rs:1-12`) and `GESVD` on CUDA/HIP (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:1-16`, `func_impl/matrix_rank.rs:1-9`, `cuda/src/linalg/doc.md:545-552`).
9. **Eigenvector normalization/scratch.** CPU BLAS standard eigenvectors are GEEV’s (unit 2-norm, largest component real); generalized eigenvectors are rescaled to unit 2-norm on both sides (`rstsr-linalg-traits/src/blas_impl/eig.rs:17-22`; `ref_impl_blas.rs:190-210,236-241`). Faer standard right eigenvectors are rescaled to unit 2-norm (`faer_impl/eig.rs:7-16,25-44`). CUDA/HIP `eig`/`eigvals` use the shared no-write-back walker and return the vendor GEEV right eigenvectors without an extra rescale step (`cuda/src/linalg/ref_impl_blas.rs:136-154,178-263`), but generalized `eig` does not exist there. Inputs are scratch on CPU BLAS and CUDA/HIP: an in-order owned or mutable input may be overwritten when its batch needs no broadcast (`blas_impl/eig.rs:35-39`); HIP may leave an in-order mutable `A` intact but it must still be treated as destroyed (`crates-device/rstsr-hip/support.md:303-307`; test hook `eig_mutable_input_destroyed` in `crates-device/rstsr-hip/tests/linalg_func/func_f64/mod.rs:97-99`).
10. **`lstsq` rcond semantics are backend-dependent.** `rstsr-linalg-traits/src/blas_impl/lstsq.rs:7-28`: reference LAPACK clamps `rcond <= 0`/`>= 1` to `eps`, but some vendor builds count every nonzero singular value there; `crates-device/rstsr-mkl/tests/README.md:22-27` records oneMKL 2026.2 as such a build, so the shared test accepts either defensible rank. NaN `rcond` is an error.
11. **KML has no other linalg-family exceptions found.** KML auto list covers `eig`, `eigh`, `eigvals`, `svd`, `svdvals`, and all CPU-only families; only `eigvalsh` is specialized with the 2-D limit. (The standard n-D `eigvalsh` test discrepancy is in §2.1.)
12. **Optional CUDA/HIP norm nuance** (not required for availability wording): CUDA/HIP `matrix_norm` supports `'fro'`/`'nuc'` and `±2`; `vector_norm` rejects `'fro'`/`'nuc'` (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:5-6,30-45,92-130`).

---

## 3. Target file: `rstsr/src/docs/cheatsheet_linalg.md`

Per-line edit map. The existing text is at lines 1–217. Unless noted, the rest of each bullet remains valid; where a semantic qualifier is called out, do not broaden the availability phrase without it.

1. **L3–6 (intro)** — current “backed here by the **faer** device … (the BLAS-backed devices implement the same functions with more overloads; that is out of scope for this page)” is stale/ambiguous. Recommended replacement:
   > The `rt::linalg` family, illustrated here on the **faer** device. It requires the `linalg` feature; the examples use `DeviceFaer`, which additionally requires `faer`. The CPU BLAS devices (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate) and CUDA/HIP (`DeviceCuda`, `DeviceHip`) also implement this family, with additional entries and overloads; this page is `DeviceFaer`-scoped, and the notes below record where the other device families differ. For core tensor operations see the [core cheat sheet](crate::cheatsheet).
   Optional: the L88 heading “`DeviceFaer` backend notes” now contains many cross-backend availability notes; “Backend notes” is less misleading, though not required.
2. **L90–93 (`lstsq`)** — replace “**BLAS-only** … there is no `DeviceFaer` least-squares entry” with:
   > **`lstsq`** is **implemented by the CPU BLAS devices only** (LAPACK `GELSD`): there is no `DeviceFaer` or CUDA/HIP least-squares entry.
   Replace the rcond-clamp sentence (L91–93) with:
   > `lstsq((&a, &b))` uses `rcond = eps·max(M, N)`; `lstsq((&a, &b, rcond))` sets it explicitly. Reference LAPACK clamps `rcond <= 0` or `>= 1` to machine epsilon, but some vendor builds (e.g. oneMKL) treat those values as a zero cutoff, so the rank is backend-dependent there; SciPy rejects negatives, and a NaN `rcond` is an error.
   Evidence: `blas_impl/lstsq.rs:7-28`; `crates-device/rstsr-mkl/tests/README.md:22-27`. Rest of L93–100 (result shapes, `residuals`, ownership, `b` unmodified) matches CPU `blas_impl/lstsq.rs`; keep.
3. **L101–102 (`solve_symmetric`)** — replace with:
   > **`solve_symmetric`** has **no `DeviceFaer` implementation**; it is provided by the CPU BLAS devices and CUDA/HIP (HIP refuses `f64`/`c64`/`c32` solves with a right-hand side; CUDA’s complex Hermitian solve needs `Xhetrf`/`Xhetrs`). On `DeviceFaer`, use `solve_general`, or an eigensolver-based approach.
4. **L103–104 (`lu`/`lu_factor`/`lu_solve`)** — replace “**BLAS-only**: there are no `DeviceFaer` entries.” with:
   > **implemented by the CPU BLAS devices and CUDA/HIP**: there are no `DeviceFaer` entries.
   The existing bullets (singular matrix no error, `inf`/`NaN` from `lu_solve`, in-place destruction and `b` write-back) agree with the CUDA/HIP headers (`crates-device/rstsr-cuda/src/linalg/func_impl/lu.rs:18-29`, `lu_factor.rs:16-25`, `lu_solve.rs:33-46`); no further qualifier needed.
5. **L125–126 (`ldl`)** — replace opening with:
   > **`ldl`** (SciPy `ldl`, LAPACK `SYTRF` / `HETRF`) is **implemented by the CPU BLAS devices and CUDA/HIP**: there is no `DeviceFaer` entry. (HIP refuses the complex Hermitian form; CUDA’s complex Hermitian form needs a toolkit exporting `Xhetrf`/`Xhetrs`.)
   Existing bullets match CUDA/HIP behavior: default `Lower` under both orders, singular `d` not an error, complex-symmetric `ldl((&a, false))` (`crates-device/rstsr-cuda/src/linalg/func_impl/ldl.rs:10-38`).
6. **L135–137 (`cho_factor` / `cho_solve`)** — replace “**BLAS-only**: there are no `DeviceFaer` entries.” with:
   > **implemented by the CPU BLAS devices and CUDA/HIP**: there are no `DeviceFaer` entries.
   **L145 must also change** if broadened to CUDA/HIP:
   > On the CPU BLAS devices, a non-positive-definite matrix raises the `POTRF` error (`info = i`); on CUDA/HIP the failed slice is NaN-filled and recorded in the poison slot by default, and the call raises the `POTRF` error only with `linalg_check_info`.
   Other `cho_factor`/`cho_solve` details (triangle, ownership, either-order factor) match `crates-device/rstsr-cuda/src/linalg/func_impl/cho_factor.rs:11-32` and `cho_solve.rs:33-46`.
7. **L155–163 (`matrix_norm`/`vector_norm`/`matrix_rank`/`matrix_power`)** — replace the whole bullet with:
   > **`matrix_norm` / `vector_norm` / `matrix_rank` / `matrix_power`** are implemented on the Faer device, the CPU BLAS devices, and CUDA/HIP (same array-API semantics as the Faer entries above; the SVD-based orders and the rank use `GESDD` on CPU BLAS devices and `GESVD` on CUDA/HIP, without `U`/`Vᵀ`). On the CPU BLAS devices and CUDA/HIP an owned or mutable `matrix_power` input is raised **in place** (pass `a.view()` to keep it; Faer always returns a fresh output). A singular base with a negative exponent **errors** on the CPU BLAS devices (`InvalidValue` from the `GETRF` behind `inv`; an in-place input is then unspecified), NaN-fills the failed slice and records it in the poison slot by default on CUDA/HIP (`InvalidValue` under `linalg_check_info`), and returns `inf`/`NaN` entries on Faer; NumPy raises.
   This fixes the current ambiguity that the in-place/error behavior might be read as covering Faer; evidence in §2.6 and §2.8.
8. **L164–165 (`eigvalsh`)** — replace with:
   > **`eigvalsh`** on Faer handles the **standard** problem only; generalized eigenvalues on Faer go through `eigh((&a, &b, uplo, type))`. Generalized `eigvalsh` tuple forms exist on the CPU BLAS devices and CUDA/HIP, not Faer; `DeviceKML`’s specialized `eigvalsh` handles 2-D inputs only.
9. **L166–173 (`eig` / `eigvals`)** — replace with:
   > **`eig` / `eigvals`** on Faer handle the **standard** problem only (`eig(&a)`, `eigvals(&a)`; right eigenvectors). The generalized form (`eig((&a, &b, side))`, `eigvals((&a, &b))`) is **CPU BLAS only**; CUDA/HIP return `UnImplemented` for it, and Faer has no generalized form. The `EigSide` selections (`Left` / `Both` / `None`; bare form `Right`) and the `Homogeneous` `(α, β)` spectrum are available on the CPU BLAS devices; on CUDA/HIP only `Right` / `None` and the standard `Homogeneous` form (`β = 1`) are implemented, with left/both and generalized requests refused. The eigenvalues are always complex and unsorted on all backends; generalized eigenvectors (CPU BLAS only) are rescaled to unit 2-norm (as SciPy does). On the CPU BLAS devices and CUDA/HIP the inputs are consumed as scratch: an in-order owned or mutable input is destroyed when its batch needs no broadcast (on HIP an in-order mutable `A` may be left intact, but it must still be treated as destroyed).
   Evidence: CPU forms/ownership/normalization `blas_impl/eig.rs:1-39`, `ref_impl_blas.rs:169-246`; CUDA/HIP refusal `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:187-213`, `crates-device/rstsr-hip/support.md:292-307,353-357`; scratch behavior `blas_impl/eig.rs:35-39`; Faer right-only/normalized `faer_impl/eig.rs:1-16,25-44`.
   Optional runtime-strictness caveat: “standard `eig`/`eigvals` on CUDA/HIP also require a vendor runtime exporting `Xgeev`” (§2.2).
10. **L174–175 (`schur`)** — replace “**BLAS-only**: there is no `DeviceFaer` entry.” with:
    > **implemented by the CPU BLAS devices only**: there is no `DeviceFaer` or CUDA/HIP entry.
11. **L185–186 (`sqrtm` / `logm` / `funm` / `fractional_matrix_power`)** — replace “**BLAS-only**: there is no `DeviceFaer` entry.” with:
    > **implemented by the CPU BLAS devices only**: there is no `DeviceFaer` or CUDA/HIP entry.
12. **L203 (`expm`)** — replace “is **BLAS-only**:” with:
    > is **implemented by the CPU BLAS devices only**: there is no `DeviceFaer` or CUDA/HIP entry.
13. **L208–209 (`cosm` … `tanhm`)** — replace “are **BLAS-only** and” with:
    > are **implemented by the CPU BLAS devices only** and
14. **L216–217 (builders)** — replace with:
    > The builder structs (`EighArgs`, `SVDArgs`) are available on the CPU BLAS devices and CUDA/HIP, not on Faer; they take 2-D operands only. `EighArgs` is for `eigh` and `eigvalsh` (the latter requires `eigvals_only(true)`), and `SVDArgs` is for `svd` and `svdvals` (the latter requires `full_matrices(None)`). On Faer, use the tuple overloads shown above.
    `EighArgs` availability/2-D is accepted-doc-backed (`docs/eigh.md:230-232`, `docs/eigvalsh.md:179-181`, `traits_def.rs:402-435`). The `SVDArgs` details are **source-only** (`traits_def.rs:863-877` has no prose docs; `blas_impl/svd.rs:123-153`, `blas_impl/svdvals.rs:81-110`); keep the parenthetical if useful, but do not attribute it to accepted G3b docs.
15. **Minor/optional** — L20–22 lists `LstsqResult` in the generic multi-output sentence on a Faer-scoped page; the backend note already says no Faer `lstsq`, so it is not stale, but it can be qualified. **Do not add generalized `eig`/`eigvals` rows to the Faer table**: the executable cheat-sheet test is Faer-only (`rstsr/tests/cheatsheet_linalg.rs:28-97`, with `eigh_generalized` at `:90-97` and right-only `eig` at `:65-78`), and generalized nonsymmetric forms do not exist on `DeviceFaer`; keep them in the backend notes. Faer generalized `eigh` rows are valid and tested (`rstsr/tests/cheatsheet_linalg.rs:90-97`).

---

## 4. Target file: `rstsr/src/docs/array_api_standard_extension.md`

1. **L33–36 (`solve` note)** — replace final clause:
   > … faster; `solve_symmetric` is implemented by the CPU BLAS devices and CUDA/HIP (not `DeviceFaer`; HIP refuses `f64`/`c64`/`c32` solves with a right-hand side).
   `solve_triangular` is already available on all three families (`faer_impl/mod.rs:1-18`; CPU auto list; CUDA/HIP 25-entry list) if the author chooses to state it.
2. **L37–40 (generalized eigenproblem)** — replace with:
   > - `eigh` / `eig` / `eigvalsh` / `eigvals` fulfill the standard (non-generalized) form on the Faer device, the CPU BLAS devices, and CUDA/HIP; the generalized eigenvalue problem is an RSTSR extension. Generalized `eigh((a, b, uplo, type))` works on all three families; generalized `eigvalsh((a, b, uplo, type))` exists on the CPU BLAS devices (2-D only on `DeviceKML`) and CUDA/HIP, not Faer; generalized `eig((a, b, side))` / `eigvals((a, b))` (`A v = λ B v`) exist on the CPU BLAS devices only (CUDA/HIP return `UnImplemented`).
   This is the key stale claim: current “BLAS devices only” both includes CUDA/HIP for generalized `eig`/`eigvals` (false: they refuse) and excludes Faer/CUDA from generalized `eigh` (false: they support it).
3. **L41–45 (`EigSide` / `Homogeneous`)** — replace with:
   > - `eig` / `eigvals` always return complex eigenvalues (and, for `eig`, the requested `EigSide` eigenvector blocks, `EigSide::Right` by default), in backend order (unsorted). `eigvals((a, Homogeneous))` returns the `(α, β)` pair stacked as `(..., 2, n)` on a row-major device (`(2, n, ...)` on a column-major one) instead of `λ = α / β`; the standard form has `β = 1`. On the CPU BLAS devices all `EigSide` values and both standard and generalized `Homogeneous` forms are available; on CUDA/HIP only `Right` / `None` and the standard `Homogeneous` form (`β = 1`) are implemented (left/both and generalized requests return `UnImplemented`); `DeviceFaer` provides only `eig(a)` / `eigvals(a)` with right eigenvectors.
   Shape note: source docs `traits_def.rs:334-338` give `(..., 2, M)` row-major / `(2, M, ...)` column-major; `stack_shape` in `rstsr-linalg-traits/src/stack.rs:29-34` confirms. Optional runtime caveat: standard `eig`/`eigvals` on CUDA/HIP require vendor `Xgeev` at run time.
4. **L46–48 (`lstsq`)** — replace “implemented by the BLAS devices only” with:
   > implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry).
5. **L49–52 (`lu`/`lu_factor`/`lu_solve`)** — replace with:
   > … they are implemented by the CPU BLAS devices and CUDA/HIP (there are no `DeviceFaer` entries).
6. **L53–55 (`ldl`)** — replace with:
   > … it is implemented by the CPU BLAS devices and CUDA/HIP (there is no `DeviceFaer` entry; HIP refuses the complex Hermitian form, and CUDA’s complex Hermitian form needs `Xhetrf`/`Xhetrs`).
7. **L56–58 (`schur`)** — replace with:
   > … it is implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry).
8. **L59–62 (`sqrtm`/`logm`/`funm`/`fractional_matrix_power`)** — replace with:
   > … they are implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry).
9. **L63–65 (`expm`)** — replace with:
   > … it is implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry).
10. **L66–70 (`cosm`…`tanhm`)** — replace with:
    > … they are implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry).
11. **L71–74 (`cho_factor`/`cho_solve`)** — replace with:
    > … they are implemented by the CPU BLAS devices and CUDA/HIP (there are no `DeviceFaer` entries).
    If the page later discusses failure semantics, note the CUDA/HIP non-PD policy difference from §2.5.
12. **L75 (feature note)** — current statement is true but incomplete. Optional refinement:
    > The `rt::linalg::*` functions require the `linalg` cargo feature together with the corresponding device feature (`faer`, `openblas`, `mkl`, `blis`, `aocl`, `kml`, `accelerate`, `cuda`, or `hip`).
    Wiring: `rstsr/Cargo.toml:97-105` (`linalg` enables the CPU device crates’ `linalg` features; `faer` enables `rstsr-linalg-traits?/faer` at `:45`). Accepted `docs/eigh.md:16-19` says examples use `linalg + faer`, with `openblas` additionally for `DeviceOpenBLAS`.
13. **Optional builder note** — the extension page currently makes no builder claim, so there is nothing stale to correct. If the roadmap wants builders synced here too, add one sentence after L45 or L74:
    > The builder forms `EighArgs` (`eigh` / `eigvalsh`) and `SVDArgs` (`svd` / `svdvals`) are available on the CPU BLAS devices and CUDA/HIP, not `DeviceFaer`; they take 2-D operands only.
    Keep the page code-block-free (spec page convention; no Rust blocks).

---

## 5. Source/test evidence index

### Target docs

- `rstsr/src/docs/cheatsheet_linalg.md` — intro L3–6; result structs L20–23; eigh rows L29–36; eig rows L42–46; backend notes L88–217; builders L216–217.
- `rstsr/src/docs/array_api_standard_extension.md` — table rows L9–10, L28–29; notes L31–75; feature note L75.

### Accepted G3b docs and trait docs

- `rstsr-linalg-traits/src/docs/eigh.md:3-19` (generalized problem; Faer builder/mutable absence); `:41-57` (ownership, generalized read-only, builder); `:63-67` (driver/eig_type); `:224-232` (overload list); `:332-340` (failure policy: CPU/Faer vs CUDA/HIP).
- `rstsr-linalg-traits/src/docs/eigvalsh.md:10-18` (scratch, builder, generalized forms on CPU BLAS/CUDA/HIP, not Faer; KML 2-D); `:39-58` (ownership); `:169-181` (overload list); `:258-269` (KML InvalidLayout; failure policy).
- `rstsr-linalg-traits/src/traits_def.rs:264-273` (`EigSide` docs; stale “BLAS devices” wording), `:334-346` (`Homogeneous` docs; stale “BLAS devices only”), `:356-381` (`EighResult` docs), `:402-435` (`EighArgs_` docs; CPU BLAS/CUDA/HIP and Faer no builder), `:471-498` (`EighArgs`), `:863-877` (`SVDArgs_` fields, no prose docs), `:902-903` (`QrMode`; stale binary wording).
- `rstsr-linalg-traits/src/prelude.rs:24-29` (`EighArgs`, `SVDArgs` exported in `rstsr_structs`).

### Faer impls

- `rstsr-linalg-traits/src/faer_impl/mod.rs:1-18` — module set / absence of CPU-only families.
- `rstsr-linalg-traits/src/faer_impl/eigh.rs:74-124` (generalized helper), `:248-360` (standard/generalized tuple impls; no builder/mutable).
- `rstsr-linalg-traits/src/faer_impl/eigvalsh.rs:61-115` (standard only).
- `rstsr-linalg-traits/src/faer_impl/eig.rs:1-16` (standard only, right only, normalized), `:25-44` (normalization), `:107-130` (impl).
- `rstsr-linalg-traits/src/faer_impl/eigvals.rs:1-6` (standard only), `:51-69` (impl).
- `rstsr-linalg-traits/src/faer_impl/svd.rs:79-115`, `:44-55` (`svdvals.rs`); no `SVDArgs`.
- `rstsr-linalg-traits/src/faer_impl/matrix_power.rs:1-7` (fresh output, `inf`/`NaN` on singular negative power).

### CPU BLAS devices

- `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:1-37`; identical in MKL/BLIS/AOCL/Accelerate; `crates-device/rstsr-kml/src/linalg_auto_impl/mod.rs:1-36`.
- `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs:21-24,68-71,121-125` (2-D assertions), `:185-211` (`EighArgs` impls), `linalg_spec_impl/mod.rs:1`.
- `crates-device/rstsr-kml/tests/README.md:27-33`; `crates-device/rstsr-kml/tests/tests_linalg_func.rs:1-5`; shared test `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/eigvalsh.rs:31-68,99-103`.
- `rstsr-linalg-traits/src/blas_impl/eigh.rs:132-217` (standard), `:227-293` (generalized), `:297-324` (EighArgs); `blas_impl/eigvalsh.rs:127-209` (standard), `:219-285` (generalized), `:288-314` (EighArgs).
- `rstsr-linalg-traits/src/blas_impl/eig.rs:1-39` (overloads, normalization, scratch), `:82-255` (standard/full args/side), `:257-543` (generalized); `blas_impl/eigvals.rs:1-24`, `:60-97` (standard), `:99-172` (generalized).
- `rstsr-linalg-traits/src/blas_impl/svd.rs:123-153`, `blas_impl/svdvals.rs:81-110`; `ref_impl_blas.rs:2014-2046` (SVD driver).
- `rstsr-linalg-traits/src/blas_impl/lstsq.rs:7-28`; `crates-device/rstsr-mkl/tests/README.md:22-27`.
- `rstsr-linalg-traits/src/blas_impl/matrix_power.rs:7-16`; `blas_impl/norm.rs:1-14`; `blas_impl/matrix_rank.rs:1-12`.
- `rstsr-linalg-traits/src/blas_impl/cho_factor.rs:25-28`.
- `rstsr-linalg-traits/src/ref_impl_blas.rs:169-246` (eig docs/normalization), `:190-210` (rescale), `:236-241` (generalized eigenvalue handling).
- `rstsr-linalg-traits/tests/doc_draft/eigh.rs:235-275`; `eigvalsh.rs:95-143` (OpenBLAS EighArgs builder tests, including `eigvals_only(true)`, `ev`/`evd`/`gv`/`gvd` drivers, subset refusal).

### CUDA/HIP

- `crates-device/rstsr-cuda/src/lib.rs:191` (25 entries), `:221-224` (CPU-only entries absent), `:505` (`pub mod linalg`).
- `crates-device/rstsr-cuda/src/linalg/func_impl/mod.rs:1-28`; `crates-device/rstsr-hip/src/linalg/func_impl/mod.rs:1-28` (identical).
- `crates-device/rstsr-cuda/src/linalg/doc.md:40-62` (Xgeev/Xhetrf gating), `:479-490` (25 entries), `:504-517,564-581` (eigh/eigvalsh forms/drivers), `:545-552` (SVD/GESVD), `:583-590` (standard eig/eigvals limits and Xgeev).
- `crates-device/rstsr-cuda/src/linalg/ref_impl_blas.rs:136-154` (standard eig GEEV), `:187-213` (eig refusal), `:271-343` (eigh standard/generalized), `:816-844` (SVD driver).
- `crates-device/rstsr-cuda/src/linalg/func_impl/eigh.rs:145-225` (standard), `:236-299` (generalized), `:303-324` (EighArgs); `eigvalsh.rs:140-217`, `:228-291`, `:294-320`.
- `crates-device/rstsr-cuda/src/linalg/func_impl/eig.rs:1-2` (limits), `:46-225` (standard/side/Homogeneous), `:247-517` (declared generalized, refused); `eigvals.rs:1-2`, `:39-76` (standard), `:78-149` (declared generalized).
- `crates-device/rstsr-cuda/src/linalg/func_impl/lu.rs:18-29`; `lu_factor.rs:16-25`; `lu_solve.rs:33-46`; `ldl.rs:10-38`; `cho_factor.rs:11-32`; `cho_solve.rs:33-46`; `solve_symmetric.rs:17-21`; `matrix_power.rs:11-25`; `norm.rs:1-16`; `matrix_rank.rs:1-9`; `svd.rs:129-156`; `svdvals.rs:87-112`.
- `crates-device/rstsr-hip/support.md:187-189` (25 entries), `:289-307` (complex eigh support; standard eig/homogeneous/left-both/generalized and dynamic-linking), `:334-357` (HIP solve/ldl/eig refusals); `crates-device/rstsr-hip/tests/README.md:146-182` (HIP refusal details); `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs:20-46` (compiled entries), `:84-99` (eig capability hooks); HIP twin `:19-45`, `:85-99`.
- `crates-device/rstsr-hip/src/lib.rs:1-17` (shared CUDA/HIP linalg tree; identical `func_impl` verified by diff).

### Facade wiring/tests

- `rstsr/Cargo.toml:45` (`faer` enables `rstsr-linalg-traits?/faer`), `:97-105` (`linalg` feature), `:143-147` (cheat-sheet test feature requirements).
- `rstsr/src/prelude.rs:172-177` (`linalg` prelude module exports); `rstsr-linalg-traits/src/prelude.rs:11-20,24-29` (functions and structs).
- `rstsr/tests/cheatsheet_linalg.rs:28-97` — Faer-only cheat-sheet test; generalized `eigh` tested at `:90-97`; right-only standard `eig` at `:65-78`. No cross-backend/device availability tests.
- `rstsr/src/lib.rs:32-39,57-68` — target docs included from facade crate docs.

---

## 6. Verified vs unestablished

**Verified by reading current source/tests/accepted docs**

- All three-family, CPU BLAS + CUDA/HIP, and CPU-BLAS-only groupings in §1.
- The split of `eig`/`eigvals` overloads: CPU BLAS supports left/both/generalized and arbitrary `EigSide`; CUDA/HIP support only standard right/none plus standard `Homogeneous`; Faer supports only bare standard right.
- KML `eigvalsh` 2-D assertions for both standard and generalized forms; only `eigvalsh` is specialized on KML.
- Builder impls (`EighArgs`, `SVDArgs`) on CPU BLAS and CUDA/HIP, absence from Faer, 2-D operand types, and `eigvals_only(true)` / `full_matrices(None)` requirements.
- SVD/GESVD driver differences; failure-policy differences for `cho_factor` and `matrix_power`; `lstsq` rcond policy and the oneMKL divergence; eig normalization/scratch statements; `Homogeneous` row/column-major shapes.
- Accepted G3b docs are consistent with current source on the points they cover (`eigh.md`, `eigvalsh.md`).

**Not established by this scout**

- No compilation, doctest, or test was executed; no claim that CPU BLAS/CUDA/HIP/KML tests currently pass.
- Runtime behavior and toolkit availability (Xgeev/Xhetrf, HIP refusals, dynamic-linking, KML n-D standard `eigvalsh` test outcome, MKL rcond runtime behavior) are documented/source-declared, not executed.
- No GPU hardware/CUDA/HIP toolkit was exercised.
- `SVDArgs` builder behavior has no accepted prose docs and no dedicated doc_draft test; the builder field rules in §2.7/§3.14 are source-only.
- KML standard n-D `eigvalsh`: source asserts 2-D and the accepted G3b doc says 2-D only, but the test wiring/README only documents the n-D generalized skip; whether the n-D standard test cell is currently skipped, failing, or otherwise not run is unresolved.

---

## 7. Out-of-scope observations

- `rstsr-linalg-traits/src/traits_def.rs:270-273` (`EigSide`) and `:334-338` (`Homogeneous`) still say “BLAS devices” / “BLAS devices only”; `rstsr-linalg-traits/src/faer_impl/eig.rs:15-16` says generalized/left/homogeneous forms are “BLAS-device forms”; `traits_def.rs:902-903` (`QrMode`) says “the faer device and the BLAS devices” although CUDA/HIP implement it too. These belong to a future linalg-family docstring pass, not the two facade pages; do not treat them as authoritative over current impls / accepted G3b docs.
- The KML standard n-D `eigvalsh` source/test mismatch (§2.1) should be resolved or documented by the KML owner. It does not change the accepted “KML 2-D only” doc claim, but it affects any claim about KML test coverage.
- The cheatsheet’s only executable check is the Faer-only integration test; prose availability edits are not covered by it. The extension page has no Rust blocks/tests to update.
- No generated device matrix should be introduced; these pages are curated cheat-sheet/spec pages, and availability differences belong in the existing backend notes/prose. No Rust code blocks should be added to `array_api_standard_extension.md`.
- No edits were made to `rstsr` or any other trajectory file while producing this fact pack.

# G4B Semantic Scout: `eigh` / `eigvalsh`

**Status:** Final bounded scout report. Read-only source/document inspection; no code, test, or tracked-doc edits were made by this scout, and no tests, GPU runs, or numerical experiments were performed.

**Pins / sources used**

- RSTSR: `/home/a/rstsr_pack/rstsr`, HEAD `6c9d958c` plus current docs-revamp writer edits in the working tree.
- SciPy reference checkout: `/home/a/Git-Others/scipy`, commit `dcd143708c` (per writer/docs notes).
- faer: 0.24.4 in local cargo registry, `/home/a/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/faer-0.24.4`; resolved version pinned at `rstsr/Cargo.lock:502-504`.
- LAPACK reference: `/home/a/Git-Others/lapack`.
- API-doc policy consulted: `/home/a/rstsr_pack/.agents/skills/api-doc-conventions/SKILL.md` and `references/linalg-traits.md`.

**Scope boundaries**

- Questions: (1) SciPy `overwrite_a`/`overwrite_b` versus RSTSR `a` forms; (2) Faer standard complex diagonal; (3) generalized builder mutable `b`; (4) `eigvalsh` examples/links structure.
- **KML test-mismatch investigation is excluded** and was not performed.
- The CUDA/HIP internal builder doc discrepancy is reported as an **out-of-scope finding**; no fix was made.

---

## Executive conclusions

1. **SciPy overwrite analogy is narrow.** The nearest analogue is SciPy `overwrite_a=True` for the **standard `eigh` problem with eigenvectors** on a writeable, 2-D, F-contiguous, LAPACK-compatible array: both SciPy source and RSTSR can return eigenvectors in the caller's input buffer. But SciPy's flags are *permission/hints* with silent copy fallback and no documented output-aliasing guarantee, while RSTSR's mutation is selected by the Rust type and guarantees standard-form write-back (including for off-order mutable inputs). Do not present RSTSR mutable/owned forms as equivalent to SciPy overwrite flags, and do not import "may improve performance" or "copied into a fresh buffer" phrasing as RSTSR contracts.
2. **Faer standard complex diagonal is not stripped before tridiagonalization.** RSTSR performs no canonicalization for Faer standard forms. faer 0.24.4 copies the selected triangle including the full complex diagonal and uses that diagonal inside its Householder/tridiagonal updates; only after tridiagonalization does it extract the real part. The current writer statement ("faer 0.24.4 takes the real part of the diagonal after its tridiagonal reduction") is true about extraction but incomplete/misleading if read as "the imaginary diagonal is ignored beforehand." Pass exactly Hermitian input.
3. **Mutable `b` should be documented as scratch/unspecified.** CPU BLAS and CUDA/HIP write in-place mutable `b` (CPU through LAPACK's Cholesky-factor overwrite; CUDA/HIP through solver/pack-writeback), leave off-order mutable `b` untouched via a dropped work copy, and copy read-only `b`. The CPU Cholesky-factor post-state is real for a successful in-place CPU BLAS solve but is conditional, backend-dependent, and not a suitable public contract. Standardize the public wording on scratch/unspecified; optionally note that an off-order work-copy solve leaves `b` untouched.
4. **`eigvalsh` links/example structure is sound.** Keep the one common standard example and the required per-mode order example; generalized examples remain on `eigh` (already linked). The `eigvals_only(true)` builder example is unique to `eigvalsh` and optional, not a generalized/shared duplicate. An optional sentence explicitly pointing generalized examples to `eigh` would make the split clearer.

---

## 1. SciPy `overwrite_a` / `overwrite_b` versus RSTSR `a` forms

### 1.1 SciPy evidence

**Public signatures and docs**

- `scipy.linalg.eigh` signature and defaults (`lower=True`, `eigvals_only=False`, `overwrite_a=False`, `overwrite_b=False`, `type=1`, `driver=None`): `/home/a/Git-Others/scipy/scipy/linalg/_decomp.py:308-310`.
- `eigvalsh` signature/defaults: `_decomp.py:932-934`; `eigvalsh` forwards to `eigh(..., eigvals_only=True)` at `_decomp.py:1047-1050`.
- Parameter docs for `overwrite_a`/`overwrite_b` at `_decomp.py:340-345`: "Whether to overwrite data in `a` (may improve performance). Default is False. See `tutorial_linalg_overwrite`." Same for `b`.

**Documented contract (tutorial)**

`doc/source/tutorial/linalg.rst:981-1015` states:

- By default, SciPy linalg functions preserve inputs and make copies internally.
- `overwrite_*` means the operation is *allowed* to work in place; `overwrite_a=True` "only indicates that it *may* work in-place."
- In-place work requires a LAPACK-compatible dtype, Fortran order, and `ndim == 2`; batched arrays use an internal buffer.
- If conditions fail, a copy is made silently, with no warning/diagnostic.
- `linalg.rst:1055-1065`: even for in-place cases, the guarantee is only that inputs and outputs share *some* part of the memory buffer; `a_inv is af` may be false.

**Runtime gating and mechanics**

- Python computes `overwrite_a = overwrite_a or _datacopied(a1, a)` and then requires `a1.ndim == 2 and a1.flags["F_CONTIGUOUS"]` for standard and generalized calls (`_decomp.py:499-502`, `:520-527`); same schema for `b`.
- C++ rechecks `usable_in_place` (2-D, writeable, F-contiguous) at `/home/a/Git-Others/scipy/scipy/linalg/src/batched_linalg/_common_array_utils.hpp:126-136` and gates the overwrite flags at `_batched_linalg_module.cpp:782-783`.
- `w` eigenvalues are always fresh. For `eigh` with eigenvectors requested, when `overwrite_a` is honored, the returned `Z` plane is set to the input array (`_batched_linalg_module.cpp:785, 795-805`; `_linalg_eig.hpp:246-252`). Workspace copies are skipped for overwritten operands (`_linalg_eig.hpp:444-460`, `:479-486`); the in-place F-order path / C-order copy occurs at `_linalg_eig.hpp:555-562`.
- For `eigvals_only` (`jobz='N'`), no `Z` is created: `overwrite_a=True` destroys `a` with no output aliasing. LAPACK `?sygvd` leaves the Cholesky factor in `b` when `INFO <= N` (`/home/a/Git-Others/lapack/SRC/dsygvd.f:105-113`), but SciPy's `eigh` docs do not promise a post-state for `b`.

**SciPy uncertainty**

- No SciPy run was performed. Output aliasing for `eigh` is established from source, not documented as a guarantee; at Python level the returned `v` may be a view sharing the buffer rather than the identical array object, consistent with the tutorial's shared-memory wording.
- The tutorial states general rules that may not cover every driver/batch condition; Python and C++ source checks were used to confirm the actual gates.

### 1.2 RSTSR evidence

- Current public contract ([`eigh.md:44-60`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigh.md#L44-L60), [`eigh.md:63-80`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigh.md#L63-L80), [`eigvalsh.md:9-10`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigvalsh.md#L9-L10), [`eigvalsh.md:53-59`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigvalsh.md#L53-L59)):
  - Read-only `a` is left untouched; outputs are fresh.
  - On CPU BLAS devices and CUDA/HIP, mutable-view or owned standard-form `a` receives the eigenvectors; an off-order mutable input is solved in a contiguous work buffer that is written back.
  - Faer owned standard input is consumed but returns freshly allocated outputs.
  - Generalized tuple forms are read-only; the builder may write into a mutable `b`, per [`EighArgs_`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/traits_def.rs#L429-L432).
  - `eigvalsh` mutable/owned inputs on CPU BLAS/CUDA/HIP are scratch; contents unspecified after the call.
- Implementation:
  - Standard CPU BLAS: [`blas_impl/eigh.rs:39-53`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/blas_impl/eigh.rs#L39-L53) uses `overwritable_convert_with_order`, solves, and calls `clone_to_mut` for write-back; read-only results become owned fresh buffers (`:140-146`).
  - Standard mutable/owned dispatch: [`blas_impl/eigh.rs:172-190`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/blas_impl/eigh.rs#L172-L190) returns the input tensor as `eigenvectors`.
  - `overwritable_convert_with_order`: [`tensor_mutable.rs:203-247`](/home/a/rstsr_pack/rstsr/rstsr-core/src/tensor/tensor_mutable.rs#L203-L247) — read-only owned copy; mutable matching layout `Mut`; otherwise `ToBeCloned(a, buffer)` with `clone_to_mut` write-back.
  - Faer standard passes a zero-copy view (`faer_impl/eigh.rs:20-33`, `:245-258`; `device_faer/conversion.rs:10-26`); Faer generalized canonicalizes `a`'s selected triangle (`faer_impl/eigh.rs:148-169`).
  - `EighResult` ownership: [`traits_def.rs:368-372`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/traits_def.rs#L368-L372).

### 1.3 Verdict: where the analogy works and stops

**Appropriate only for:** standard `eigh`, eigenvectors requested, writeable 2-D F-contiguous LAPACK-compatible input, and `overwrite_a=True` honored. In that case both SciPy source and RSTSR may place eigenvectors in the caller's buffer; SciPy source aliases `Z` to the input and RSTSR returns the input tensor as `eigenvectors`.

**Where it stops:**

1. **Permission versus guarantee.** SciPy flags are hints; the docs say the routine *may* work in place, and it silently copies when conditions are unmet; SciPy does not document output aliasing. RSTSR selects mutation by type (`&mut` view or owned tensor) and guarantees write-back for mutable/owned standard `a`, including off-order mutable inputs through a work buffer.
2. **Default behavior.** SciPy defaults to `overwrite_*=False` and preserves inputs; RSTSR has no overwrite flag: read-only inputs are always left untouched with fresh outputs, and mutable/owned inputs opt into mutation.
3. **Copy/in-place conditions.** SciPy only works in place for writeable 2-D F-contiguous LAPACK dtypes; C-order and stacked arrays silently copy. RSTSR handles stacks and off-order mutable inputs via work-buffer write-back.
4. **Eigenvalues-only.** SciPy `overwrite_a=True` + `eigvals_only=True` destroys `a` with no output alias; this matches RSTSR's scratch/unspecified semantics for mutable/owned `eigvalsh` inputs.
5. **Faer owned `a`.** Faer consumes owned `a` but returns fresh outputs; there is no overwrite/aliasing, so the analogy should not be extended to it.
6. **Read-only copying.** Do not adopt "copied into a fresh buffer" as a general RSTSR contract. On CPU BLAS, read-only input is copied into a fresh buffer; on Faer, RSTSR passes a view and faer copies the required triangle internally. Current "left untouched" wording is the correct backend-independent statement.

### 1.4 Safe wording

If a SciPy porting note is added (none currently exists; the current ownership wording is already safe):

> SciPy's `overwrite_a`/`overwrite_b` are opt-in hints (`False` by default): SciPy documents that the routine may work in place and silently copies when the array is not a writeable 2-D F-contiguous LAPACK dtype. RSTSR selects mutation by argument ownership instead: read-only inputs are left untouched; a mutable or owned standard-form `a` receives the eigenvectors, using a work buffer written back when its layout does not match the call order; `eigvalsh` scratch inputs, and a mutable generalized `b`, have unspecified contents after the call. For standard-form `a`, RSTSR performs the write-back even for off-order mutable inputs, unlike SciPy's silent-copy fallback.

Additional safe points:

- Do not write "RSTSR mutable `a` is equivalent to `overwrite_a=True`" or "read-only `a` is copied into a fresh buffer" as general claims.
- If mentioning defaults only: SciPy defaults to preserving inputs; RSTSR preserves read-only inputs and uses argument ownership to select mutation.
- Avoid importing SciPy's "may improve performance" performance framing; RSTSR's distinction is semantic/type-level, not a performance hint.

---

## 2. Faer standard complex diagonal

### 2.1 RSTSR call path

- Faer standard `eigh`: [`faer_impl/eigh.rs:20-33`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/faer_impl/eigh.rs#L20-L33) obtains the uplo, forwards `a.into_faer()` and `uplo` to `self_adjoint_eigen`; no diagonal canonicalization. Standard entry `faer_impl_standard_eigh_f` at `:44-57`; owned standard passes a view at `:245-258`; dispatch at `:281-297`.
- Faer `eigvalsh`: [`faer_impl/eigvalsh.rs:22-31`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/faer_impl/eigvalsh.rs#L22-L31) forwards directly to `self_adjoint_eigenvalues`; no canonicalization.
- Read-only view → `MatRef` is zero-copy: [`device_faer/conversion.rs:10-26`](/home/a/rstsr_pack/rstsr/rstsr-core/src/device_faer/conversion.rs#L10-L26).
- Faer's **generalized** form is different: it copies the selected triangle of `a` and realifies `a`'s diagonal before its Cholesky-based reduction ([`faer_impl/eigh.rs:148-169`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/faer_impl/eigh.rs#L148-L169)); `b` is passed to `llt` without analogous canonicalization (`:171-174`).
- Existing Faer complex tests explicitly zero the diagonal imaginary part before calling eigh/eigvalsh, with the comment "faer does not ensure the diagonal is real, so we need to do it ourselves" ([`tests/test_faer_func/func_c64.rs:47-65`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/tests/test_faer_func/func_c64.rs#L47-L65), `:68-76`). No test pins a nonzero imaginary diagonal for the Faer standard path.

### 2.2 faer 0.24.4 evidence

- Entry: `self_adjoint_eigen` → `SelfAdjointEigen::new` (Side::Lower passes `A.canonical()`, Side::Upper passes `A.adjoint().canonical()`) → `new_imp` → `self_adjoint_evd`: `/home/a/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/faer-0.24.4/src/linalg/solvers.rs:406-411`, `:1429-1462`.
- `self_adjoint_evd` copies the lower triangle with `trid.copy_from_triangular_lower(A)` and runs `tridiag_in_place`: `src/linalg/evd/mod.rs:305-320`; `copy_from_triangular_lower` includes the diagonal and copies its full complex value (`src/mat/matmut.rs:813-849`, `Diag::Include`).
- Real extraction happens **after** tridiagonalization: `src/linalg/evd/mod.rs:321-340` extracts `trid[(i,i)].real()` and real/abs off-diagonal entries when forming the tridiagonal problem.
- However, the diagonal participates beforehand in the tridiagonal/Householder updates:
  - `tridiag.rs:482-489` constructs `y1` from the diagonal `a11` (a complex value);
  - `tridiag.rs:358-373` applies the fused tridiagonal op to `A22` (which includes its diagonal) and adds `z` to `y2`;
  - `tridiag.rs:454-475` includes `A22`'s diagonal in the `k=0` triangular products;
  - `tridiag.rs:312-316` updates the trailing column with `y` before `:328-331` builds the next Householder vector; for `n >= 3`, step-0 diagonal terms enter `y`, update `A21`, and feed the next reflector.
  - No `.real()` stripping of the diagonal occurs before these steps.
- Therefore: the current statement is accurate that the real part is extracted after tridiagonal reduction, but it must not be read as "the imaginary diagonal is ignored until extraction." Source shows the imaginary diagonal is carried into the updates and can influence them.

### 2.3 Safe wording

Replace the Faer-standard clause in [`eigh.md:202-209`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigh.md#L202-L209) with:

> RSTSR canonicalizes nothing in Faer's standard forms. Faer 0.24.4 tridiagonalizes the selected triangle with the complex diagonal as supplied and extracts the diagonal's real part only when the tridiagonal problem is formed; a nonzero imaginary diagonal is therefore not discarded beforehand and should not be assumed to have no effect. Pass exactly Hermitian input.

Also clarify that Faer's generalized form realifies `a`'s diagonal, not `b`'s; `b` goes to `llt` uncannonicalized. `eigvalsh.md` has no separate complex-diagonal paragraph; its "same numerical rules as `eigh`" reference (`eigvalsh.md:3-5`, `:176-185`) means fixing `eigh.md` covers it.

**Uncertainty:** no numerical experiment was run. The source-level dependency is established, but the exact change in eigenpairs is input-dependent. faer documents the routine only as "assuming it is self-adjoint," so behavior for non-Hermitian diagonal input is unspecified; the safe call is to require exactly Hermitian input. This is not a statement about how large the effect is for any particular matrix.

---

## 3. Generalized builder mutable `b` (CPU BLAS and CUDA/HIP)

### 3.1 Current public promises

- [`EighArgs_`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/traits_def.rs#L429-L432): "A mutable `b` is destroyed by the driver when it is solved in place (on CPU BLAS it is left holding its Cholesky factor), and is left untouched when the solve runs in a work copy."
- [`eigh.md:63-67`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigh.md#L63-L67) and [`eigvalsh.md:62-66`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/src/docs/eigvalsh.md#L62-L66): generalized tuple forms read both operands; builder may write into mutable `b`, as `EighArgs_` documents.
- `EighResult` (`traits_def.rs:368-372`) covers ownership of `a`/eigenvectors; no ownership promise for `b`.
- `eigvalsh.md:9-10` says mutable/owned `a` is scratch; it does not separately state `b` contents.

### 3.2 CPU BLAS mechanics

- Builder in [`rstsr-blas-traits/src/lapack_eigh/sygvd.rs:47-86`](/home/a/rstsr_pack/rstsr/rstsr-blas-traits/src/lapack_eigh/sygvd.rs#L47-L86):
  - Call order is chosen from `a`'s layout preference, else device default: `get_output_order(&[], &[(a.c_prefer(), a.f_prefer())], device.default_order())` (`:56`); `b`'s preference does not choose the order.
  - `overwritable_convert_with_order` for `a` and `b` (`:57-58`).
  - Driver at `:82`; returns `(w, a.clone_to_mut())` at `:85`. `b` is dropped and never `clone_to_mut`'d.
  - Consequence: in-order mutable `b` → `TensorMutable::Mut`, LAPACK writes the caller's buffer; off-order mutable `b` → `ToBeCloned`, solved in a work buffer, caller's `b` untouched; read-only `b` → owned copy, caller's `b` untouched.
- CPU pack bridge [`rstsr-blas-traits/driver_impl/lapack/eigh/sygvd.rs:36-58, 127-137`](/home/a/rstsr_pack/rstsr/rstsr-blas-traits/driver_impl/lapack/eigh/sygvd.rs#L36-L58):
  - ColMajor passes caller `a`/`b` pointers directly to LAPACK (`:36-54`).
  - RowMajor packs both; returns before unpack on `info != 0` (`:127-129`); transposes both `a` and `b` back on success (`:130-136`).
  - OpenBLAS/MKL may use the `lapacke` feature (`crates-device/rstsr-openblas/Cargo.toml:43-44`, `crates-device/rstsr-mkl/Cargo.toml:38-39`), delegating to `LAPACKE_?sygvd` (`rstsr-blas-traits/driver_impl/lapacke/eigh/sygvd.rs:9-30`); that path was not separately traced.
- LAPACK `DSYGVD` docs: on exit, if `INFO <= N`, `B` is overwritten by the triangular factor `U` or `L` from the Cholesky factorization of `B` (`/home/a/Git-Others/lapack/SRC/dsygvd.f:105-113`).
- `doc_draft/eigh.rs` currently pins this CPU detail: after a successful OpenBLAS in-place solve with mutable `b`, `b` equals `[[2, 0], [0, 2]]` (the Cholesky factor of `diag(4,4)`), and an off-order mutable `b` is untouched ([`doc_draft/eigh.rs:356-370`](/home/a/rstsr_pack/rstsr/rstsr-linalg-traits/tests/doc_draft/eigh.rs#L356-L370)). Other shared CPU conformance tests use mutable `a` and read-only `b`; this doc_draft test is the only current `b`-contents pin found.

### 3.3 CUDA/HIP mechanics

- Builder: [`crates-device/rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs:70-115`](/home/a/rstsr_pack/rstsr/crates-device/rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs#L70-L115) (HIP twin at `crates-device/rstsr-hip/src/linalg/lapack_eigh/sygvd.rs:70-115`) chooses order from `a`'s preference/device default (`:88`), converts both `a` and `b` (`:89-90`), calls the driver (`:108`), returns `(w, a.clone_to_mut())` (`:114`), and drops `b`.
- Driver: [`crates-device/rstsr-cuda/src/driver_impl/cusolver/eigh/sygvd.rs:259-343`](/home/a/rstsr_pack/rstsr/crates-device/rstsr-cuda/src/driver_impl/cusolver/eigh/sygvd.rs#L259-L343):
  - packs both `a` and `b` (`:303-304`; HIP-only diagonal-imag zeroing on `A` at `:305-313`);
  - computes (`:314-330`);
  - declines write-back on failure (`:335-339`);
  - unpacks **both** `a` and `b` on success (`:340-341`).
- Layout helpers [`crates-device/rstsr-cuda/src/linalg/layout.rs:65-99, 114-157`](/home/a/rstsr_pack/rstsr/crates-device/rstsr-cuda/src/linalg/layout.rs#L65-L99): ColMajor uses caller pointers directly (`scratch: None`); RowMajor packs to tight column-major scratch and unpacks back only on success.
- HIP mirrors this; the HIP driver module doc explicitly states both operands are written back only on `info == 0`, and that "`b` is destroyed by the routine, so the builder reports `info` on `a` and `w` only" ([`rstsr-hip/src/driver_impl/cusolver/eigh/sygvd.rs:16-24`](/home/a/rstsr_pack/rstsr/crates-device/rstsr-hip/src/driver_impl/cusolver/eigh/sygvd.rs#L16-L24)).
- Thus in-place mutable `b` is written on CUDA/HIP (directly by the solver for ColMajor, or through RowMajor unpack on success); off-order mutable `b` is a work copy that is dropped, so the caller's buffer is untouched; read-only `b` is copied.

### 3.4 Existing tests and what they promise

- CPU: `doc_draft/eigh.rs:343-370` pins OpenBLAS in-place `b` = Cholesky factor and off-order mutable `b` untouched. No shared CPU conformance test asserts `b` contents; mutable-`b` coverage is confined to this doc_draft case.
- CUDA: `test_linalg_builders.rs:860-884` tests mutable-`a` write-back only; `:886-909` is an allocation witness showing mutable ColMajor `a` and `b` use no result allocation beyond `w` ("sygvd, mutable col-major a and b: w only"), but it does not assert `b` contents. `:911-952` tests that a failed RowMajor call under `linalg_check_info` leaves a mutable `a` untouched (the writeback-only-on-`info == 0` user contract); `b` is read-only there.
- HIP: `tests/entry_develop/test_eigh_manifest.rs` covers read-only generalized tuples; no `b`-contents promise found.
- Therefore no existing test promises general `b` post-state across devices; only the CPU OpenBLAS doc_draft test pins the Cholesky factor, and the CUDA allocation witness shows in-place consumption of mutable `b`.

### 3.5 Recommendation and safe wording

**Recommendation:**

- Standardize the public `EighArgs_` contract on **mutable `b` is scratch; its contents after the call are unspecified**. Optionally retain the layout nuance, because current behavior and profile §7 (in-place conditions and off-order mutable inputs) care: when the solve runs in a work copy (off-order mutable `b`), the caller's `b` is left untouched; read-only `b` is preserved.
- **Do not retain "on CPU BLAS it is left holding its Cholesky factor" as a public contract.** It is mechanically supported for a successful in-place CPU BLAS solve via the DD/LAPACK path (LAPACK `?sygvd` docs + OpenBLAS doc_draft pin), but it is conditional on success and call order, does not hold in a work copy, is backend-dependent (LAPACKE not independently verified here), and is not something a caller should rely on. If maintainers value the observed fact, qualify it explicitly as a non-contractual CPU BLAS implementation detail for successful in-place solves only. If `doc_draft/eigh.rs:362` is meant to mirror the public contract, consider relaxing the exact-factor assertion; no test/code changes were made by this scout.
- Align CUDA/HIP builder docs with the driver (out-of-scope finding below).

**Suggested `EighArgs_` replacement** (primary, keeps layout nuance; currently at `traits_def.rs:429-432`):

> Ownership: a read-only `a` is left untouched and the eigenvectors are freshly allocated; a mutable `a` receives the eigenvectors. A mutable `b` is scratch: when it is used in place, its contents after the call are unspecified and must not be read; when the solve runs in a work copy, the caller's `b` is left untouched. Pass a read-only `b` when its values are needed afterwards.

Shorter alternative if strict minimalism is preferred: "A mutable `b` is scratch; its contents after the call are unspecified and must not be read." This is safe but drops the off-order-untouched detail.

**Suggested wording for the CUDA/HIP internal builder comment** (out of scope; not edited):

> `b` is scratch; when used in place, its contents after the call are unspecified. A mutable `a` is written through for every layout (in place or from a work copy); an immutable operand is solved from a copy.

### 3.6 Out-of-scope finding: CUDA/HIP internal doc discrepancy

This was **not fixed** here and is outside the docs-revamp API-doc scope:

- **Misleading builder comment:** `crates-device/rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs:70-74` (identical text in `rstsr-hip/src/linalg/lapack_eigh/sygvd.rs:70-74`) says "`b` is consumed as scratch and never written back. A mutable input is written through for every layout; an immutable one is solved from a copy."
- **Contradiction:** the CUDA/HIP driver packs `b` (`driver_impl/cusolver/eigh/sygvd.rs:303-304`) and unpacks `b` back on success (`:340-341`); layout helpers pass the caller pointer directly for ColMajor and unpack RowMajor scratch (`linalg/layout.rs:65-99, 114-157`); the HIP driver module doc explicitly says both operands are written back on `info == 0` (`rstsr-hip/src/driver_impl/cusolver/eigh/sygvd.rs:19-21`). The CUDA/HIP allocation doc also says row-major `sygvd` has pack scratches of `a` and `b` that are written back (`crates-device/rstsr-cuda/src/linalg/doc.md:386-395`; HIP copy same).
- **Interpretation:** the builder comment's "never written back" is inaccurate if read literally as `b` never affecting the caller's buffer; likely it was intended to describe `b` not being returned as an output. The driver/unpack code and the module/allocation docs are the reliable sources. This should be corrected separately if CUDA/HIP internal documentation is in scope later.

**Uncertainty:** exact cuSOLVER/hipSOLVER post-call contents of `b` were not audited; what matters is that RSTSR may write it in place and the safe contract is scratch/unspecified. LAPACKE-backed CPU paths were not traced for `b` semantics. Failure paths differ: RowMajor skips write-back on `info != 0`, while ColMajor passes caller buffers directly, so failure contents are not a contract either. CPU Cholesky-factor behavior is confirmed for the reference-LAPACK path on success; the OpenBLAS doc_draft test concretely pins a 2x2 case.

---

## 4. `eigvalsh` examples and links

### 4.1 Current structure and links

- Intro (`eigvalsh.md:3-5`) links `eigh`, states the same standard/generalized problems, shape/matrix-axis/batching/triangle/numerical rules, and that this page documents differences. Difference list (`:7-14`) covers return type, scratch semantics for mutable/owned inputs, `eigvals_only(true)` builder requirement, and device support for generalized/builder forms.
- Warning div (`:16-31`) states the order-dependent matrix/eigenvalue-axis/batch/uplo behavior and links `order_semantics` at `:29`.
- Call forms (`:33-49`) enumerate standard, generalized, and builder forms; Parameters (`:51-70`) cover `a`, `uplo`, `b`, `eig_type`, `args`; Returns (`:72-82`); Device support (`:84-98`); Panics (`:100-119`).
- `# Examples` (`:121-174`): exactly three blocks:
  1. standard Faer example (`:123-136`) — one common eigvalsh example;
  2. stacked RowMajor/ColMajor order example (`:138-162`) — shows both modes, which is required by the order-dependent notice (core §4; profile §6); both eigenvalues outputs have shape `[2, 2]` and differ in printed values;
  3. builder example with `DeviceOpenBLAS` and `eigvals_only(true)` (`:164-174`) — eigvalsh-specific; not generalized.
- No generalized example is rendered in `eigvalsh.md`. Generalized examples/behavior are on:
  - `eigh.md:119-182` (standard, stack/order, generalized tuple with `b`, `eig_type=1/2`);
  - `EighArgs` doc example (`traits_def.rs:489-499`) using read-only `b`;
  - hidden `doc_draft/eigvalsh.rs` tests (`:75-93` generalized tuple, `:95-143` builder/generalized/refusals), which are validation, not displayed examples.
- Existing `eigh` links from `eigvalsh.md`: intro (`:3-5`), numerical notes (`:176-185`, including generalized/ordering notes), See also (`:227-228`: "the reference for shapes, axes, batching, and the generalized problem types").

### 4.2 Assessment

- The current structure already avoids duplicating generalized examples while preserving the required common example and required order behavior.
- The stack example is necessarily duplicated from `eigh` because each order-dependent anchor needs at least one example per affected mode; only the generalized example is left to `eigh`.
- The builder example is not shared/generalized and does not duplicate `eigh`; it teaches eigvalsh's distinct `eigvals_only(true)` requirement. It is the only optional block if strict minimalism is desired ("one common example plus required order behavior"); dropping it or moving it to `EighArgs` docs would be safe under the policy, though keeping it is consistent with "add another only when it teaches a distinct, caller-relevant behavior."
- All seven relevant links in `eigvalsh.md` (`eigh` intro/numerical/See also, `order_semantics`, `EighArgs`, `EighArgs_`, `EighArgs`/`EighResult` See also) appear present; link resolution was not rustdoc-built.

### 4.3 Optional wording and minor observation

Optional sentence for `# Examples` (or after the generalized bullet in `# Call forms`):

> The generalized features and their examples are on [`eigh`]; the examples here cover the eigenvalues-only return and the two device orders.

Minor observation: both orders in the stack example produce shape `[2, 2]`, so axis placement is visible only from the values, not the shape. This still satisfies the per-mode requirement; if a shape-level demonstration were wanted, a non-square stack (e.g. `[3, 2, 2]`) would show `[3, 2]` vs `[2, 3]`, but that is optional and would change doctest output.

---

## 5. Verification status / residual uncertainty

- **Read-only:** no edits, commits, tests, GPU runs, or numerical experiments were performed. The only file written is this report.
- **KML:** excluded; no KML test-mismatch investigation was performed.
- **SciPy:** no runtime test; docs/source checked at the pinned checkout.
- **faer:** source analysis only; exact numerical effect of a nonzero imaginary diagonal was not measured; faer's behavior for non-Hermitian input is unspecified.
- **Mutable `b`:** source traced for CPU DD/LAPACK and CUDA/HIP; exact solver buffer contents on GPU not audited; LAPACKE-backed CPU paths not traced; no test promises general `b` contents.
- **Docs:** rustdoc link resolution not built; structural/link checks are against the current working tree only.
- **CUDA/HIP internal builder comment discrepancy** is reported above as out of scope and remains unmodified.

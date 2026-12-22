# G4B Independent Semantic Review: `eigh` / `eigvalsh` / `EighArgs` concise exemplar

**Reviewer:** `concise-glm-semantic` (independent semantic review, GLM-5.4).

**Status:** Final bounded report. Read-only source/document inspection of the
revised, uncommitted exemplar; no edits, commit, fetch, rebase, push, archived
branch, test, or GPU run was performed. The only file written is this report.

**Reviewed state**

- RSTSR: `/home/a/rstsr_pack/rstsr`, HEAD `6c9d958c` plus exactly four
  uncommitted files:
  - `rstsr-linalg-traits/src/docs/eigh.md`
  - `rstsr-linalg-traits/src/docs/eigvalsh.md`
  - `rstsr-linalg-traits/src/traits_def.rs` (`EighResult`, `EighArgs_`,
    `EighArgs` doc comments)
  - `rstsr-linalg-traits/tests/doc_draft/eigh.rs` (module header only)
- Policy: `api-doc-conventions` SKILL.md and `references/linalg-traits.md`.
- Inputs: `G4B-CONCISE-EXEMPLAR.md`, `G4B-SEMANTIC-SCOUT.md`; current source
  and tests are the authority.
- Evidence pins: faer 0.24.4 (`Cargo.lock:502-504`), SciPy `dcd143708c`,
  CUDA/HIP shared driver tree (`rstsr-hip/src/driver_impl` and `linalg` are
  symlinks to the CUDA crate).

**Scope exclusions (not investigated, not raised):** the KML shared n-D
`eigvalsh` test mismatch; the out-of-scope CUDA/HIP internal builder comment
"`b` ... never written back" (`crates-device/rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs:70-74`
and its HIP twin).

---

## Verdict

**One acceptance blocker (Major, M1). No Critical findings.** Every other
in-scope statement is correct against source, and the restructuring loses no
caller-critical fact relative to HEAD.

The blocker is the one the lead flagged in advance: the `EighArgs_` ownership
bullets are shared by `eigh` and `eigvalsh` and describe only `eigh`.

---

## Major — acceptance blocker

### M1. The shared `EighArgs_` ownership bullets misstate `eigvalsh`

**Location**

- `rstsr-linalg-traits/src/traits_def.rs:431-432` (current):
  > a read-only `a` is left untouched, and the eigenvectors are freshly
  > allocated; a mutable `a` receives the eigenvectors;
- echoed by the alias doc at `traits_def.rs:505-506`:
  > The operands are 2-D, and the returned eigenvectors may be written back
  > into a mutable `a`.

**Why it is wrong**

- The record serves both families: `traits_def.rs:402-403` ("consumed by the
  `eigh` and `eigvalsh` dispatch families") and `traits_def.rs:418-419`
  (`eigvals_only`: `eigh` requires `false`, `eigvalsh` requires `true`).
- `eigvalsh.md:70-76` explicitly delegates builder-form ownership and field
  behavior to this record, so the wrong statement is reached from the
  `eigvalsh` anchor.
- Under `eigvalsh` no eigenvectors exist, and a mutable `a` is scratch, not a
  written-through output:
  - `EigvalshAPI<DeviceBLAS> for EighArgs` calls `ref_impl_eigh_simple_f`
    (`blas_impl/eigvalsh.rs:294-299`);
  - with `eigvals_only` that function returns `(w, None)` and never calls
    `v.clone_to_mut()` (`ref_impl_blas.rs:158-161`); the CUDA twin is
    identical (`rstsr-cuda/src/linalg/ref_impl_blas.rs:297-300`);
  - an order-matching mutable `a` is handed to LAPACK in place and
    overwritten by the tridiagonal reduction
    (`rstsr-blas-traits/src/lapack_eigh/syevd.rs:48,62,70`);
  - an off-order mutable `a` is solved in a work copy that is dropped, so it
    is not written at all.
- Consequence: a reader of the canonical ownership page may rely on `a`
  holding eigenvectors after `eigvalsh(args)`. Bullet 1 ("eigenvectors are
  freshly allocated") is meaningless for `eigvalsh`, and bullet 2 is false.

**Minimal correction (two edits, no restructuring)**

`traits_def.rs:431-432`:

```rust
/// - a read-only `a` is left untouched, and the outputs are freshly allocated;
/// - a mutable `a` is written through by [`eigh`], which returns the eigenvectors
///   in it (also when the solve runs in a work copy); under [`eigvalsh`] it is
///   scratch, with unspecified contents after the call;
```

`traits_def.rs:505-506`, replace the last sentence with:

```rust
/// documented on [`EighArgs_`]. The operands are 2-D; [`eigh`] writes the
/// eigenvectors into a mutable `a`, while [`eigvalsh`] uses it as scratch.
```

With this change `eigvalsh.md:58-60` remains the conservative owner of the
scratch detail, and the two anchors and the record agree. No test or
doc_draft change is required (the wording describes behavior the existing
tests already exercise).

---

## Minor — non-blocking

### m1. The work-buffer clause is exact only for the tuple forms

`eigh.md:58-60`: "Mutable view of the standard problem on CPU BLAS devices and
CUDA/HIP: receives the eigenvectors; when its layout does not match the device
order, the solve runs in a contiguous work buffer that is written back into
it."

- In the tuple forms the call order is the device default order
  (`blas_impl/eigh.rs:27,39`; CUDA `func_impl/eigh.rs:39,51`), so the clause
  is exact.
- In the builder form the call order follows `a`'s own layout preference
  (`rstsr-blas-traits/src/lapack_eigh/syevd.rs:49,57`; CUDA twin
  `lapack_eigh/syevd.rs:79-80`), so a contiguous mutable `a` in the other
  order is still solved in place; the work buffer is limited to layouts with
  no matching preference.
- The sentence sits under the `a` parameter shared by both form families and
  is unchanged from HEAD, so this is a precision issue, not a regression.

Suggested fix: begin the clause with "In the tuple forms, when its layout does
not match the device order, ...".

### m2. The HIP diagonal bullet uses internal route names

`eigh.md:217-219`: "HIP zeroes the imaginary part of `a`'s diagonal before the
standard solve and before the typed generalized solve, never for `b` and not
on the generic generalized route."

- Factually correct (see Verified, item 4).
- "Typed" and "generic" name the legacy `cusolverDn<t>sygvd` and the 64-bit
  `cusolverDnXsygvd` routes; neither is visible to a docs.rs reader and the
  caller cannot select the route.

Suggested fix: "...before the standard solve and before the generalized solve
on its legacy route only (never for `b`)."

### m3. Write-back happens on success only

`map_lapack_info(...)?` precedes `clone_to_mut`
(`rstsr-blas-traits/src/lapack_eigh/syevd.rs:71-73`; `sygvd.rs:83-85`), so
after a failing call an off-order mutable `a` is untouched while an in-place
one holds partial LAPACK scratch. The docs promise nothing for a panicking
call, so there is no contradiction; an optional "on success" qualifier on
"receives the eigenvectors" would be more precise.

---

## Verified correct against source (no finding)

### 1. Contract loss relative to HEAD

Every removed fact has one clear canonical home.

| HEAD fact | Current home | Status |
| --- | --- | --- |
| Read-only `a` "copied into a fresh buffer" | `eigh.md:57` "left untouched" | Intentional drop; Faer passes a zero-copy view (`faer_impl/eigh.rs:25`) |
| Faer owned input consumed, fresh outputs | `eigh.md:61-62`, `traits_def.rs:368-372` | Present |
| Off-order mutable input solved in a work buffer | `eigh.md:58-60` | Present (see m1) |
| Generalized tuple forms read-only, inputs unmodified | `eigh.md:69-70`, `eigvalsh.md:68-69`; source `blas_impl/eigh.rs:62-67` takes `TensorView` only | Present |
| Builder takes 2-D operands only | `eigh.md:46-48`, `traits_def.rs:408-409`, `445-454` (`Ix2` by type) | Present |
| Mutable `b` Cholesky-factor promise | Replaced by scratch/unspecified (`traits_def.rs:433-435`) | Intentional (maintainer decision) |
| `driver` accepted names and defaults | `traits_def.rs:425-427`; `eigh.md:101-102`, `243-248` | Present |
| Builder refusals (unknown driver, subset, `eigvals_only`) | `traits_def.rs:418-427`, each with its error kind; `eigh.md:115`, `eigvalsh.md:117` link it | Present |
| CUDA/HIP NaN-fill and poison slot; `InvalidValue` under `linalg_check_info` | `eigh.md:117-120`, `eigvalsh.md:119-122`; source `rstsr-cuda/src/linalg/info.rs:83-87` | Present, correct |
| Faer requirement statement for the examples | `eigh.md:94-95`, `eigvalsh.md:91-92` ("facade feature `linalg` and the feature of the device in use") | Present, generalized |
| Dropped examples (uplo on non-symmetric input, batched generalized, mutable in-place, refusals) | Facts stated in prose (`eigh.md:12-14`, `55-63`); tests remain in `doc_draft/eigh.rs` | No fact lost; consistent with the exemplar goal |

### 2. Device support statements

- `DeviceCpuSerial` implements none: no `EighAPI`/`EigvalshAPI` impl exists
  for `DeviceCpuSerial`, `DeviceCpu`, or `DeviceCpuRayon` anywhere in the
  workspace.
- `DeviceFaer`: standard forms for `&TensorAny`, `TensorView`, and owned
  `Tensor` (`faer_impl/eigh.rs:242-298`, `faer_impl/eigvalsh.rs:55-111`); no
  `TensorMut` form, no builder form; generalized tuple forms read-only
  (`faer_impl/eigh.rs:304-364`). `eigvalsh` has no generalized form.
- Six CPU BLAS devices: each wires the shared n-D `eigh.rs`
  (`linalg_auto_impl/eigh.rs` symlink) and the four drivers (`syev`, `syevd`,
  `sygv`, `sygvd`; byte-identical across the six). OpenBLAS, MKL, BLIS, AOCL,
  Accelerate also wire `eigvalsh.rs`. KML omits the shared `eigvalsh.rs` and
  uses `linalg_spec_impl/eigvalsh.rs`.
- KML (`eigvalsh.md:98-100`, `112-114`): tuple forms assert `ndim == 2` with
  `InvalidLayout` (`linalg_spec_impl/eigvalsh.rs:23,70,123-124`) and report
  an invalid `eig_type` as `InvalidLayout` (`:125`). The builder form is 2-D
  by type. Matches the text.
- CUDA/HIP: full form set (`rstsr-cuda/src/linalg/func_impl/eigh.rs`,
  `eigvalsh.rs`); the builder form accepts only `"evd"`/`"gvd"`
  (`rstsr-cuda/src/linalg/ref_impl_blas.rs:292-295`, `322-325`).
- No unqualified "supported" label, no status taxonomy, no generated
  capability framing, no CI or repository path in the device prose.

### 3. SciPy `overwrite_a` / `overwrite_b` comparison (`eigh.md:251-258`, `eigvalsh.md:214-217`)

Verified at SciPy `dcd143708c`:

- Signature defaults `overwrite_a=False`, `overwrite_b=False`
  (`scipy/linalg/_decomp.py:307-310`).
- Tutorial (`doc/source/tutorial/linalg.rst:983-1015`): inputs are preserved
  by default; `overwrite_a=True` "only indicates that it *may* work
  in-place"; in-place requires a LAPACK-compatible dtype, Fortran order, and
  `ndim == 2`; otherwise a copy is made; "completely opaque ... no warnings
  or diagnostic output".
- `linalg.rst:1057-1058`: the only guarantee is that inputs and outputs share
  *some* part of the memory buffer.

The doc bullet is accurate on all four points:

- defaults to `False`, opt-in hints, silent-copy fallback;
- RSTSR selects mutation by Rust ownership with a guaranteed write-back
  (`blas_impl/eigh.rs:51`, `188`; CUDA `func_impl/eigh.rs:64`, `198`);
- the Faer exception: an owned `a` is consumed but outputs are fresh
  (`faer_impl/eigh.rs:255-259`);
- the `eigvalsh` local scratch difference: no write-back in the
  eigenvalues-only paths, covered by the conservative "may overwrite ...
  unspecified" wording (`eigvalsh.md:58-62`).

No performance framing was imported.

### 4. Faer complex diagonal wording (`eigh.md:207-221`)

faer 0.24.4, `self_adjoint_eigen` path:

- `Side::Lower` passes `A.canonical()`, `Side::Upper` passes
  `A.adjoint().canonical()` (`src/linalg/solvers.rs:1429-1439`).
- `self_adjoint_evd` copies the lower triangle with
  `copy_from_triangular_lower`, which includes the full complex diagonal
  (`Diag::Include`, `*dst = src.copy()`; `src/mat/matmut.rs:813-849`).
- `tridiag_in_place` uses that complex diagonal inside the updates before any
  real extraction (`src/linalg/evd/tridiag.rs:300-333`: `*a11 -= y1 +
  y1.conj()`, Householder built from the subdiagonal, `*y1 = (a11 +
  <A21, x2>) * tau_inv`; the fused trailing update includes `A22`'s
  diagonal).
- The real part is extracted only after tridiagonalization
  (`src/linalg/evd/mod.rs:332-345`: `diag[i] = trid[(i,i)].real()`).

So the text "tridiagonalizes the selected triangle with the complex diagonal
as supplied and extracts the diagonal's real part only when the tridiagonal
problem is formed" is accurate, and the caution "must not be assumed to have
no effect" is the right conservative statement. The generalized form realifies
`a`'s diagonal and mirrors the selected triangle of `a` only; `b` goes to `llt`
without canonicalization (`faer_impl/eigh.rs:148-174`). "Pass exactly
Hermitian input" closes the list correctly.

HIP and CUDA bullets:

- HIP zeroes the imaginary diagonal of packed `A` before the standard solve
  (`driver_impl/cusolver/eigh/xsyevd.rs:78-86`) and before the legacy
  generalized solve (`driver_impl/cusolver/eigh/sygvd.rs:305-313`), never for
  `B` (`sygvd.rs:23-24` module doc), and the `Xsygvd` route has no zeroing
  (`xsygvd.rs:103-104`).
- CUDA performs no canonicalization in any route.

### 5. Mutable builder `b`

- Public contract (`traits_def.rs:433-435`, linked from `eigh.md:71-72` and
  `eigvalsh.md:70-71`): scratch; unspecified contents after the call when used
  in place; untouched when the solve runs in a work copy; pass a read-only `b`
  otherwise. No public Cholesky-factor promise remains in any in-scope file.
- Source agreement:
  - CPU: call order from `a`, both operands through
    `overwritable_convert_with_order`, `b` dropped without `clone_to_mut`
    (`rstsr-blas-traits/src/lapack_eigh/sygvd.rs:56-58`, `85`);
    `overwritable_convert_with_order` (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`)
    gives `Mut` for an order-matching mutable view, `ToBeCloned` otherwise,
    `Owned` for read-only.
  - CUDA/HIP: same builder shape (`rstsr-cuda/src/linalg/lapack_eigh/sygvd.rs:88-90`,
    `114`); the driver unpacks both operands on success
    (`driver_impl/cusolver/eigh/sygvd.rs:340-341`, `xsygvd.rs:135-136`).
- The OpenBLAS `doc_draft` case (`tests/doc_draft/eigh.rs:356-362`) still
  asserts the exact Cholesky factor `[[ 2 0]\n [ 0 2]]`. That pins an
  implementation detail in a test and makes no public promise; no
  contradiction with the docs.
- No remaining contradictory in-scope statement was found.

### 6. Shared `EighArgs_` / `EighArgs` wording

See M1. This is the one place where the shared record states `eigh`-only
behavior as if it applied to both families.

### 7. Call forms, delegation, and doctests

- `# Call forms` (`eigh.md:40-51`, `eigvalsh.md:39-51`) is the single
  enumeration; no `# Overload List` or second call-form enumeration remains
  on either anchor.
- Builder and result delegation: `[`EighArgs`]`, `[`EighArgs_`]`,
  `[`EighResult`]` links resolve in-crate (main run: `cargo doc` without
  broken-link warnings). `EighResult` owns field shapes, dtypes, ownership,
  and the infallible tuple conversions (`traits_def.rs:352-381`).
- Doctests: three on `eigh` (`eigh.md:129-140`, `146-167`, `171-187`), two on
  `eigvalsh` (`eigvalsh.md:130-141`, `146-167`), one on `EighArgs`
  (`traits_def.rs:490-502`). Each displayed output matches a `doc_draft`
  twin's asserted string (`tests/doc_draft/eigh.rs:49`, `99-101`, `110-112`,
  `126`, `145`, `258-260`, `278-280`; `eigvalsh.rs` twins for its two
  examples). Generalized and builder examples are deliberately left on
  `eigh`/`EighArgs` and pointed to from `eigvalsh.md:169-171`.
- Numerical conventions: ascending order (LAPACK `SYEV`/`SYEVD`/`SYGV`/`SYGVD`,
  faer "nondecreasing"), standard orthonormality, generalized
  `B`-orthonormality for types 1 and 2 and `inv(B)`-orthonormality for type 3
  (Faer path `faer_impl/eigh.rs:176-235` agrees with LAPACK), and the
  non-uniqueness statement are all unchanged and correct.

---

## Optional / out of scope

- **Optional.** `traits_def.rs:487-488` says the example uses features
  `linalg` and `faer`, although the example itself needs only `linalg` and
  `openblas`. Unchanged from HEAD; harmless because the doctests are run with
  `--features faer` per the linalg profile.
- **Out of scope (API surface, not doc).** Faer additionally accepts
  `(a, None)` through `Option<FlagUpLo>` impls
  (`faer_impl/eigh.rs:248`, `faer_impl/eigvalsh.rs:61`); CPU BLAS and CUDA/HIP
  do not. Undocumented before and now; an asymmetry to consider later, not a
  contract loss.
- **Out of scope (observation).** faer's `self_adjoint_eigenvalues` uses
  `A.transpose()` for `Side::Upper` while `self_adjoint_eigen` uses
  `A.adjoint()` (`solvers.rs:427-429` vs `:1437-1439`). Identical for Hermitian
  input; one more reason the "Pass exactly Hermitian input" line is correct.
  No doc change needed.
- **Optional.** The SciPy driver-default (`evr`/`gvd`) pin statement is
  unchanged from HEAD; this review confirmed the signature defaults and the
  overwrite tutorial at `dcd1437`, not the driver default assignment.
- **Optional.** The `doc_draft/eigh.rs:356` comment "LAPACK overwrites it with
  its Cholesky factor" could note that it pins an implementation detail rather
  than a public promise.
- **Excluded, not raised.** KML shared n-D `eigvalsh` test mismatch; CUDA/HIP
  internal builder comment "`b` ... never written back" (recorded for separate
  follow-up).

---

## Summary for the lead

- Fix M1 (two doc-comment edits in `traits_def.rs`) before acceptance.
- m1-m3 are optional precision improvements; none blocks.
- No other blocking finding; the remaining in-scope contract is correct and
  single-homed.

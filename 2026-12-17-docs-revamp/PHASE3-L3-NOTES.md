# Phase 3 group L3: writer notes

Writer: `phase3-l3-writer` (MiniMax-M4), branch `261217/docs-revamp`, base
`9b967262`. No commit, push, rebase or fetch was performed. Nothing outside the
owned file set was edited in `rstsr` (see "Files").

## 1. Scope and sub-batches

L3 covers the eleven matrix-function families and their shared result type:

- A: `expm`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm` (plain-tensor
  results, composed over `expm`)
- B: `sqrtm`, `logm`, `fractional_matrix_power`, `funm` (results through
  `MatrixFunctionResult`)
- C: the module floors of `src/lib.rs`, `src/prelude.rs`, `src/prelude_dev.rs`,
  `src/ref_impl_blas.rs`, `src/faer_impl/mod.rs`, and the two bounded facade
  corrections

Each sub-batch had one read-only scout and one documentation-code worker for A
and B; C was scouted together with the device matrix. All nested agents are
`deepseek-account/deepseek-flash` at reasoning effort `high`.

| Agent | Role | Report |
| --- | --- | --- |
| `l3-scout-a` | source/device/test/reference facts, batch A | `L3-SCOUT-A.md` |
| `l3-scout-b` | source/device/test/reference facts, batch B | `L3-SCOUT-B.md` |
| `l3-scout-c` | device matrix, module floors, facade facts, `doc_draft` conventions | `L3-SCOUT-C.md` |
| `l3-docode-a` | `doc_draft` tests + real output, batch A (63 tests) | `L3-DOCODE-A.md` |
| `l3-docode-b` | `doc_draft` tests + real output, batch B (41 tests) | `L3-DOCODE-B.md` |

All five completed. The writer authored every docstring, the
`MatrixFunctionResult` doc comment, the module headers, the tracker rows, the
registry entries, and the facade corrections; the workers produced tests,
asserted outputs, and evidence only.

## 2. Files

In `rstsr-linalg-traits`:

- `src/docs/{expm,sinm,cosm,tanm,sinhm,coshm,tanhm,sqrtm,logm,fractional_matrix_power,funm}.md`
  (new)
- `src/traits_def.rs`: the `docs` column of the three `duplicate!` tables for
  the eleven families (anchor `include_str!`, `_f` and trait minimal) and the
  doc comments of `MatrixFunctionResult` and its two conversion methods
- `src/lib.rs`, `src/prelude.rs`, `src/prelude_dev.rs`, `src/ref_impl_blas.rs`,
  `src/faer_impl/mod.rs`: one brief `//!` header each
- `tests/doc_draft/{expm,sinm,cosm,tanm,sinhm,coshm,tanhm,sqrtm,logm,fractional_matrix_power,funm}.rs`
  (new, from the workers) and `tests/doc_draft.rs` (wiring of the eleven modules)
- `tests/tracking/doc_coverage.csv`, `tests/tracking/linalg_differences.md`

The writer added four paired-order tests
(`doc_{sqrtm,logm,fmp,funm}_stack_orders_openblas`) to the batch B files, because
the workers covered the stack only with an order-neutral `[2, 2, 2]` shape.

In `rstsr` (bounded facade corrections):

- `rstsr/src/docs/cheatsheet_linalg.md`: the complete-QR row now spells SciPy's
  mode `"full"`, with one sentence on the NumPy/Array-API spelling
- `rstsr/tests/cheatsheet_linalg.rs`: `fn qr_complete()`, the Rust side of the
  corrected row's triad
- `rstsr/tests/cheatsheet/parity.py`: the `# [cheatsheet-linalg] qr_complete`
  block
- `rstsr/src/docs/array_api_standard_extension.md`: the `ldl` bullet names
  `Xhetrf` only and assigns `Xhetrs` to `solve_symmetric`

The workers used temporary test targets (`tests/tmp_l3a.rs`, `tests/tmp_l3b.rs`);
both were deleted before integration.

## 3. Decisions taken by the writer

- **Wiring**: one script rewrote each family's row in all three tables, keeping
  the original column alignment, so the three tables stay in step. The `_f` and
  trait rows carry the anchor title plus a `See also` pointer.
- **Overload labels** recorded in `doc_coverage.csv`: `O0` for all eleven
  families. Each has one semantic form; the four argument kinds of a family
  differ only in ownership, and no family consumes its input.
- **Order notices**: every family takes the warning div and a paired
  RowMajor/ColMajor example, because the matrix axes of a stack move with the
  device default order.
- **Ownership**: every family states that all four argument forms only read the
  input and that the result is freshly allocated. This is what the tests show
  and what the source does. The `src/blas_impl/*.rs` module comments that
  called the input "consumed as scratch" were stale; the consolidated review
  pass corrected them without changing runtime lines.
- **Result delegation**: the four families of batch B state their own branch
  rule and link `MatrixFunctionResult` for the arms, the whole-stack rule, the
  conversions, and the matching requirement. The enum owns that shared behavior.
- **Examples**: `DeviceOpenBLAS` for every example, because the eleven families
  are implemented by the CPU BLAS devices only; the device and the required
  facade features are named in the prose. Every displayed line comes from a
  `doc_draft` run and is asserted there.
- **Registry**: five new `linalg_differences.md` entries (one for the seven
  `expm`-composed families, one each for `sqrtm`, `logm`,
  `fractional_matrix_power`, `funm`), all `intentional` / `accepted`.

## 4. Uncertainties and conservative treatment

| ID | Item | Evidence | Treatment |
| --- | --- | --- | --- |
| U1 | CUDA/HIP and non-OpenBLAS behavior | source only; no GPU run and no non-OpenBLAS run | The device-support text says the six CPU BLAS devices implement the families through shared source and that Faer/CUDA/HIP/`DeviceCpuSerial` reject the call at compile time; nothing is claimed as runtime-verified on another device |
| U2 | `expm` degree selection | `l3-scout-a`: the estimator uses row sums where SciPy uses column sums | `expm.md` says the chosen degree, the number of squarings, and the rounding can differ from SciPy's on a non-symmetric input; no accuracy claim |
| U3 | `expm` overflow and triangular refresh | source only (`usize_ceil_log2` maps a non-finite norm to `0`; the refresh subtracts exponentiated diagonals) | Not published; the page claims no behavior on extreme inputs beyond "no finite check is performed" |
| U4 | `sqrtm` Sylvester scaling | `l3-scout-b`: the kernel multiplies the `?TRSYL` solution by `scale` where the solution is `X / scale`; SciPy 1.18.1 does the same, SciPy `main` fixed it in `fb0a4b1e3d` | Not published as a contract; `sqrtm.md` states that no diagnostic is produced for an ill-conditioned slice and that `X X` against `A` is the caller's check. Logged as a runtime issue |
| U5 | `logm` arm rule | tests plus source | The docs state the arm rule (no negative real eigenvalue, with the complex kernel collapsing back through the negligible-imaginary-part test), not the kernel-selection rule alone |
| U6 | `fractional_matrix_power` singular fallback | source plus `doc_fmp_fractional_openblas` | The page states the `funm` fallback for a singular slice with `p > 0` and the error for `p < 0`, without promising one error message per dispatch |
| U7 | Error message text | the `rstsr_invalid!` bodies print a doubled payload (`"\"...\" = "..."`) | No message text is published; the pages state the conditions and the error kinds only |
| U8 | `f32` inputs and `Complex<f32>` closures | not tested | The pages say the exponent and the closure follow the real scalar type of the input, without a tested `f32` example |
| U9 | Zero-size and 1x1 behavior | tests | Stated per family (empty result without a driver call; scalar function of the entry) |

## 5. Out-of-scope findings for main

- `rstsr-linalg-traits/src/prelude.rs`: `ExpmAPI` is the only one of the 38
  dispatch traits that is not re-exported through `rstsr_traits`, so
  `rt::linalg::ExpmAPI` is not nameable while `expm` and `expm_f` are. No
  export was changed; the docstrings link the trait inside the crate and no
  example names it.
- `rstsr-linalg-traits/src/prelude.rs`: `PinvResult` is still missing from
  `rstsr_structs` (L2 finding, unchanged).
- `rstsr-linalg-traits/src/blas_impl/{expm,sinm,cosm,tanm,sinhm,coshm,tanhm,sqrtm,logm,fractional_matrix_power,funm}.rs`
  and the `eig` / `eigvals` / `svd` / `svdvals` / `schur` comments: corrected in
  the consolidated review-fix pass (section 9). The same class of comment in
  `src/blas_impl/{ldl,lu,lu_factor}.rs` and in the other L1 families was not in
  this group's assignment and was left untouched.
- `rstsr-blas-traits/src/matfun/inv_ssq.rs:114` (`while max_dev > seven`) and
  `:172` (`while m.is_none()`): both loops are unbounded when a Schur diagonal
  entry is `inf` or `NaN`, and `schur_is_singular_*` only tests an exact zero,
  so a non-finite slice is not rejected before them. They are reachable from
  `logm` and from the fractional `fractional_matrix_power` remainder path, and
  the call then does not return. Static trace only; no run was made. The public
  pages keep the conservative "no finite check is performed" statement. Runtime
  issue for maintainer triage.
- `rstsr-blas-traits/src/matfun/funm.rs:52-58` with `ref_impl_blas.rs`: the
  `im_max` fold uses `Float::max`, which ignores `NaN`, so a result whose
  imaginary parts are `NaN` can be reported in the `Real` arm, where SciPy's
  `np.allclose` keeps it complex. It contradicts "everywhere negligible" on a
  non-finite result only. Runtime issue for maintainer triage.
- `rstsr-blas-traits/src/matfun/{sqrtm,sqrtm_triu}.rs`: the `?TRSYL` scale
  direction (U4) is a latent wrong-result bug for extreme scaling, shared with
  SciPy 1.18.1 and fixed in SciPy `main`. Runtime issue, not a documentation
  one.
- `rstsr-blas-traits/src/matfun/expm.rs`: the degree-selection estimator
  orientation (U2) and the missing overflow fallback (U3) are runtime issues.
- `rstsr/src/docs/cheatsheet_linalg.md`: there is still no `lstsq` row
  (deferred by the L2 decisions, not added here).
- `book/docs/numpy-cheatsheet.mdx` has empty status cells for the matrix
  functions (reported by `l3-scout-a`); the book is outside this group.

## 6. Validation

- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test "*" --release --features faer -- --test-threads=1`:
  `doc_draft` 402 passed, `mod` (faer function tests) 70 passed.
- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`:
  108 passed (75 before this group, 33 new from the eleven anchors).
- `cargo doc -p rstsr-linalg-traits --no-deps --features faer` and the same
  command without `faer`: built with no warning.
- `cargo fmt --all -- --check`: clean after `cargo fmt -p rstsr-linalg-traits`.
- `git diff --check`: clean.

Facade gates, because the two bounded facade corrections changed files:

- `cargo test -p rstsr --test cheatsheet_linalg --release --features linalg`:
  14 passed, including the new `qr_complete`.
- `cargo test -p rstsr --test cheatsheet_core --release`: 12 passed. The
  checklist command `cargo test -p rstsr --test "*" --release` cannot run
  without the feature, because `cheatsheet_linalg` declares
  `required-features = ["linalg"]` and cargo rejects the whole invocation; the
  no-linalg gate is therefore run on `cheatsheet_core` alone.
- `python3 rstsr/tests/cheatsheet/parity.py`: runs clean and prints both the
  `qr_reduced` and the `qr_complete` block.
- `cargo doc -p rstsr --features linalg --no-deps` and `cargo doc -p rstsr
  --no-deps`: both built with no warning.
- `cargo clippy -p rstsr --all-targets --all-features -- -D warnings` cannot
  build in this checkout: the `cudarc` dependency fails with 290 pre-existing
  errors once the CUDA features are on. `cargo clippy -p rstsr --all-targets
  --features linalg -- -D warnings` passes.

## 7. Verification of the displayed output

Every displayed line of the eleven docstrings is asserted as a string in the
matching `doc_draft` file: the workers' `doc_*_docstring_lines_openblas` tests
cover the value, complex, scalar, stack, zero-size, and refusal blocks, and the
writer's four `doc_*_stack_orders_openblas` tests assert the paired-order shape
and slice lines.

## 8. Writer self-review pass (2026-12-19)

`l3-scout-b` reviewed the new docstrings after they were written. Its findings
were fixed in the same checkout; no new agent was spawned and no test changed.

| ID | Fix |
| --- | --- |
| S1 | `MatrixFunctionResult`: the `fractional_matrix_power` rule now names the singular positive-exponent `funm` fallback, whose result can still come back in the `Real` arm |
| S2 | `logm.md`: SciPy replaces the zero diagonal entries of an exactly singular input with `1e-20` and warns with `LogmExactlySingularWarning` or `LogmNearlySingularWarning`; the `RuntimeWarning` belongs to the wrapper's error estimate |
| S3 | `fractional_matrix_power.md`: the SciPy `NaN` result is scoped to a fractional exponent, because an integer negative exponent goes through `numpy.linalg.matrix_power`, which raises |
| S4 | `funm.md`: the Golub and Van Loan algorithm number is dropped, because the source and SciPy cite two numbers for the same recurrence |
| S5 | `expm.md`: the degree-selection estimator is described as using row sums where SciPy uses column sums, so the chosen degree, the number of squarings, and the rounding can differ on a non-symmetric input |
| S6 | `tanm.md` / `tanhm.md`: the SciPy `solve` finite check is named as a difference |
| S7 | `expm.md` / `sqrtm.md`: the SciPy size-1 zero-dimensional or one-dimensional carve-out is named as a difference |

The `src/blas_impl/*.rs` module comments that contradicted the new pages were
corrected in the consolidated review pass. Main's final delta cleanup also
fixed the nilpotent sqrtm entry, the remaining fractional-remainder bounds,
and the four kernel-buffer wording leftovers. No runtime line changed.

## 9. Consolidated review-fix pass (2026-12-19)

Inputs: `PHASE3-L3-SEMANTIC-REVIEW.md` (GLM-5.4) and
`PHASE3-L3-READABILITY-REVIEW.md` (Kimi K3.1 Pro). Every item was fixed in the
same checkout; no agent was spawned and no test, example, signature, or runtime
line changed.

### Pages and result type

| ID | Fix |
| --- | --- |
| M1 | `funm.md`: `f` is applied to the complex eigenvalues (the diagonal of the Schur form) only; the off-diagonal entries come from the Parlett divided-difference recurrence and do not call `f` |
| M2 | `fractional_matrix_power.md`: the remainder bound is `-1 < b < 1`, not `|b| <= 1/2` (the floor/ceil choice by the condition estimate can leave `b` anywhere in that interval) |
| Kimi M1 / L6 | `MatrixFunctionResult`: the dtype rule is qualified by input dtype in the opening and in both variant summaries (a real input may return either arm with different payload dtypes; a complex input has one complex dtype in both payloads and only the `Complex` arm) |
| Kimi N1 | `src/prelude.rs` header: the trait example is `EighAPI` / `SVDAPI` instead of the unexported `ExpmAPI`; no export was changed |
| L1 | `sinm.md` and the registry: the complex form is the half difference `-0.5 i (expm(i A) - expm(-i A))`, not a half sum |
| L2 | `tanhm.md`: the near-singular sentence names the hyperbolic cosine |
| L3 | `sqrtm.md` and the registry: a singular positive semidefinite matrix "still has a root, which is returned" |
| L4 | `sqrtm.md` / `logm.md` and the registry: SciPy's result is real when every value is real and complex otherwise, the data-dependent rule of the two arms |
| L5 | `tanm.md` / `tanhm.md`: the probe-only near-singular clause is replaced by "a cosine that is merely close to singular is not detected as such" |
| L7 | The eleven pages say "`DeviceCpuSerial` does not implement it", name the example device and the `linalg` / `openblas` features, and `funm.md` states that a panic inside `f` propagates; `faer_impl/mod.rs` names `batch` as the shared helper; the registry says SciPy "warns with" a `LinAlgWarning` |

### Registry (M3)

The `logm` and `fractional_matrix_power` entries now match the pages: SciPy
substitutes `1e-20` for an exactly zero diagonal and warns with
`LogmExactlySingularWarning` / `LogmNearlySingularWarning`, and the `NaN` fill
of `fractional_matrix_power` is scoped to a fractional exponent while an
integer exponent goes through `numpy.linalg.matrix_power`, which raises.

### Comment-only cleanup (M5)

Corrected comments, no runtime code or signature:

- `src/blas_impl/eig.rs`: the SciPy real-cast sentence (the spectrum was always
  complex; the eigenvectors are complex since SciPy 2.0.0) and the ownership
  sentence (an in-order mutable input may be overwritten, while a read-only or
  owned input reaches the driver as a view and is copied);
  `src/blas_impl/eigvals.rs` and the `ref_impl_eig_nd_f` comment follow the same
  wording.
- `src/blas_impl/svd.rs` and `src/blas_impl/svdvals.rs`: the "factored in place"
  sentence is gone; every slice reaches the driver as a read-only view.
- `src/blas_impl/schur.rs` and `ref_impl_schur_simple_f`: a 1x1 block holds its
  eigenvalue on the diagonal, a 2x2 block of a real form holds a conjugate pair
  that is not on the diagonal of that block.
- `src/ref_impl_blas.rs`: the three matfun stack comments no longer call an
  in-order owned input "consumed as the scratch"; it is reused as the converted
  buffer and only its view is read.
- `src/blas_impl/{expm,sinm,cosm,tanm,sinhm,coshm,tanhm,sqrtm,logm,funm,fractional_matrix_power}.rs`:
  the "consumed as scratch" sentences now state that the input is only read,
  the complex-input conversion sentence names the dtype reason why
  `into_complex` / `into_real` are unavailable there, and the
  `fractional_matrix_power` example is the tuple form.

### Validation after the review-fix pass

Re-run after every edit of this pass, with the same counts as before it:

- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test "*" --release --features faer -- --test-threads=1`:
  `doc_draft` 402 passed, `mod` (faer function tests) 70 passed.
- `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1`:
  108 passed.
- `cargo doc -p rstsr-linalg-traits --no-deps --features faer`: no warning.
- `cargo fmt --all -- --check` and `git diff --check`: clean.
- `cargo test -p rstsr --test cheatsheet_linalg --release --features linalg`:
  14 passed; `cargo test -p rstsr --test cheatsheet_core --release`: 12
  passed; `python3 rstsr/tests/cheatsheet/parity.py`: exit 0 with the
  `qr_complete` block; `cargo doc -p rstsr` with and without `linalg`: no
  warning; `cargo clippy -p rstsr --all-targets --features linalg -- -D
  warnings`: passes.
- A script re-checked the displayed output blocks of the eleven pages against
  the `doc_draft` string literals: 60 blocks, 0 unasserted.

Not green, and not green before this group either: `cargo clippy -p
rstsr-linalg-traits --all-targets --features faer -- -D warnings` reports 66
errors in the `doc_draft` test target, 56 of them in the L1/L2 files
(`lu.rs` 11, `eig.rs` 11, `eigvals.rs` 6, `lu_factor.rs` 5, `eigvalsh.rs` 5,
`eigh.rs` 5, `matrix_rank.rs` 4, `slogdet.rs` 3, `lstsq.rs` 3, and one each in
`qr.rs`, `pinv.rs`, `ldl.rs`, `cho_factor.rs`) and 16 in the new L3 files (two
each in `expm.rs`, `sinm.rs`, `cosm.rs`, `tanm.rs`, `sinhm.rs`, `coshm.rs`,
`tanhm.rs`, `logm.rs`: `needless_range_loop` in the stack-order tests and
`needless_borrows_for_generic_args` in two ownership tests). No clippy gate was
part of the L1/L2 validation, so this is a pre-existing state, not a
regression; the fixes are mechanical and test-only.

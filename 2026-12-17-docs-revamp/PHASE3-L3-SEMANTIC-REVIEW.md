# Phase 3 group L3: independent semantic review

Reviewer: `phase3-l3-glm` (GLM-5.4). Read-only review of `/home/a/rstsr_pack/rstsr`
at base `9b967262` (HEAD of `261217/docs-revamp`) plus the uncommitted L3
changes. No source edit, commit, fetch, cargo build/test or GPU run was
performed; the only commands that touched the checkout were `git status`,
`git diff`, `git log`, `cargo fmt --check` (clean), `git diff --check` (clean)
and `python3 rstsr/tests/cheatsheet/parity.py` (exit 0). The eleven families,
the shared result type, the five module headers, the two facade corrections and
both tracking files were reviewed in full, not by sampling. Review time:
2026-12-19 03:22 (+08:00).

## 1. Verdict

**Commit-ready after five bounded Medium fixes; no Critical or Major finding.**
The RSTSR-side contracts are correct against source on every family: call
forms, read-only ownership with fresh outputs, stack/matrix-axis placement
under both orders, the real/complex arm rules, the whole-stack arm, the
real-input scope of `into_complex`/`into_real`, device availability, and the
error conditions. Every displayed output block of the eleven pages is asserted
as an exact string in its `doc_draft` file (checked mechanically, 0 unasserted
blocks), and the facade QR/LDL corrections are right against SciPy, NumPy, the
Array API and the CUDA sources.

The five Medium findings are:

- M1, M2: two wrong statements in a page (`funm.md` says the closure is
  applied to the off-diagonal blocks; `fractional_matrix_power.md` promises
  `|b| <= 1/2`);
- M3: the differences registry was not updated with the writer's own S2/S3 page
  fixes, so it contradicts the pages on `logm` and `fractional_matrix_power`;
- M4, M5: two logging gaps (a non-finite input hang in `logm`/fractional `fmp`
  and the NaN arm fold are not logged; the L2 stale-comment cleanup assigned
  to L3 was neither done nor logged).

Each is a one- or two-sentence edit or a notes entry. None changes a contract,
an example, a test, or runtime code. Seven Low items (L1-L7) are wording or
optional.

## 2. What was read

- Policy: `api-doc-conventions` skill with `references/linalg-traits.md` and
  `references/overload-patterns.md` (O0 rule); `api-cheatsheet-conventions`
  §1 (artifact triad); `PHASE3-DECISIONS.md` (L1/L2 out-of-scope assignments).
- Inputs: `PHASE3-L3-NOTES.md` (all eight sections), `L3-SCOUT-A.md`,
  `L3-SCOUT-B.md`, `L3-SCOUT-C.md`, `L3-DOCODE-A.md`, `L3-DOCODE-B.md`; used
  for cross-checking, not as evidence.
- Diff (`git diff 9b967262` plus untracked): `rstsr-linalg-traits/src/traits_def.rs`
  (docs column of the 38 x 3 `duplicate!` rows, `MatrixFunctionResult` doc and
  two method docs), the five `//!` headers (`src/lib.rs`, `src/prelude.rs`,
  `src/prelude_dev.rs`, `src/ref_impl_blas.rs`, `src/faer_impl/mod.rs`),
  `tests/doc_draft.rs` (11 new modules), `tests/tracking/doc_coverage.csv`
  (11 family rows + `type:MatrixFunctionResult` + 5 module rows),
  `tests/tracking/linalg_differences.md` (5 new entries, +104 lines, read in
  full); the 11 new `src/docs/*.md` (read in full) and the 11 new
  `tests/doc_draft/*.rs` (108 `doc_` tests; the `docstring_lines`,
  `stack_orders`, `ownership` and refusal tests read in full); in `rstsr`:
  `src/docs/cheatsheet_linalg.md`, `src/docs/array_api_standard_extension.md`,
  `tests/cheatsheet/parity.py`, `tests/cheatsheet_linalg.rs`.
- Source checked against: `rstsr-linalg-traits/src/blas_impl/{fractional_matrix_power,funm,matrix_power}.rs`,
  `src/ref_impl_blas.rs` (`schur_prepare_f` `:687-`, the four slice runners
  `:954-1267`, `ref_impl_matfun_stack_f` `:1275-1380`, the expm/trig stack
  helpers `:1478-1810`), `src/prelude.rs`, `src/faer_impl/mod.rs`,
  `src/lib.rs`; `rstsr-blas-traits/src/matfun/{expm,funm,fracpow,inv_ssq,logm,sqrtm}.rs`;
  `rstsr-core/src/tensor/tensor_mutable.rs:227-247`
  (`overwritable_convert_with_order`); the six
  `crates-device/*/src/linalg_auto_impl/<family>.rs` symlinks;
  `crates-device/rstsr-cuda/src/linalg/func_impl/{ldl,solve_symmetric}.rs`,
  `driver_impl/cusolver/solve/{sytrf,sysv}.rs`; facade `rstsr/src/prelude.rs`.
- References: SciPy `dcd143708c` source (`scipy/linalg/_matfuncs.py`,
  `_matfuncs_inv_ssq.py`, `_decomp_qr.py`, `src/batched_linalg/_matfuncs_expm.c`)
  plus runtime checks on the installed SciPy 1.18.1 / NumPy 2.5.4; NumPy QR
  modes at runtime; Array API `src/array_api_stubs/_2023_12/linalg.py:483-526`;
  all under `~/Git-Others`.

## 3. Family coverage

| Surface | Verified against | Result |
| --- | --- | --- |
| `expm` | `blas_impl/expm.rs` bounds, `ref_impl_matfun_expm_f` `:1498-1540`, `matfun/expm.rs` (`pick_pade_structure` `:172-296`, `expm_kernel` `:465-509`), SciPy `_matfuncs.py:217`, `_matfuncs_expm.c:485-620` | Call form O0; read-only, fresh `zeros_f` output in the device order; 1x1 and diagonal shortcuts, triangular refresh, exact `A^8`/`A^10` norms, row-sum estimator vs SciPy `dgemv("T")` column sums, `n >= 400` switch; Panics = GESV singular denominator + driver failures; rank/dtype/sparse/overwrite differences correct (runtime: `expm(2.0)` is 1x1, float16 input converted) |
| `sinm` | `ref_impl_matfun_cos_sin_raw_f` `:1594-1621`, SciPy `_matfuncs.py:487-515` | One `expm(iA)` for real, two for complex; `-0.5 i (e^{iA} - e^{-iA})` stated correctly at `:5-6`; `0+-0i` display is the actual `-half * 0` result and asserted; rotation identity `sinh(1) R` correct. One Low slip at `:87` (L1) |
| `cosm` | same helpers, SciPy `_matfuncs.py:445-482` | `0.5 (e^{iA} + e^{-iA})`, real part of one call; half-sum sentence correct here; nilpotent example `I`; no GESV |
| `tanm` | `ref_impl_matfun_tanm_f` `:1745-1760`, `ref_impl_matfun_trig_solve_raw_f` `:1626`, GESV mapping, SciPy `tanm` = `_maybe_real(A, solve(cosm, sinm))` | GESV on `(cosm, sinm)` in the input dtype incl. 1x1; singular cosine = zero-pivot panic; SciPy `solve` finite check named as a difference (runtime: `tanm(inf)` raises `ValueError`, `sinm(inf)` does not); rotation `tanh(1) R` correct. Near-`pi/2` prose is probe-only (L5) |
| `sinhm` | `ref_impl_matfun_hyper_expm_pair_raw_f` `:1547-1557` | `0.5 (e^A - e^{-A})` in the input dtype, two `expm` calls; rotation `sin(1) R` correct; no GESV |
| `coshm` | same | `0.5 (e^A + e^{-A})` in the input dtype, two `expm` calls; rotation `cos(1) I` correct; no GESV |
| `tanhm` | `ref_impl_matfun_tanhm_f` `:1794-1809` | GESV on `(coshm, sinhm)`; singular hyperbolic cosine panic; SciPy `solve` finite check; rotation `tan(1) R` correct. One Low slip at `:148` (L2) |
| `sqrtm` | `ref_impl_matfun_sqrtm_slice_f` `:954-`, `sqrtm_keep_real` `:870-875`, `matfun/sqrtm.rs:103,160` (1x1), SciPy `sqrtm` `_matfuncs.py:337-443` | Arm rule (negative real eigenvalue -> `Complex`, real 2x2 block stays `Real`) matches `sqrtm_keep_real`; singular not an error (PSD root, nilpotent `inf` asserted); no diagnostic; SciPy `LinAlgWarning` for singular/ill-conditioned (runtime: 1 and 2 warnings); SciPy 1.18.1 is data-dependent (real for `diag(1,4)` and the rotation, complex for `diag(1,-4,9)`) |
| `logm` | `ref_impl_matfun_logm_slice_f` `:1002-1044` (branch at `:1014-1044`), `logm_keep_real` `:936-941`, `schur_is_singular_*` `:881-930`, `matfun/logm.rs:145` | Arm rule (negative real eigenvalue -> complex kernel -> `Complex`; 2x2 blocks -> complex kernel -> `Real` when imaginary part negligible) holds; singular = `InvalidValue`; `+pi` and rotation values asserted; SciPy singular handling (1e-20 replacement, `LogmExactlySingularWarning`, wrapper `RuntimeWarning`) matches source and runtime |
| `fractional_matrix_power` | `blas_impl/fractional_matrix_power.rs:60-81` (integer path through `a.view()` copy), `ref_impl_matfun_fmp_slice_f` `:1155-1267`, `fmp_keep_real` `:946-951`, `matfun/fracpow.rs:110-185`, SciPy `_matfuncs_inv_ssq.py:670-715` | Tuple form, `p: T::Real`; integer -> `matrix_power` (dtype kept, `p = 0` identity, `p < 0` invert); NaN/inf -> error; singular `p < 0` -> error, singular `p > 0` -> `funm` fallback (`Real` possible); rotation -> `Complex`; ownership test covers the integer path with a mutable view; SciPy NaN scoped to fractional `t` (runtime/source). **M2**: `|b| <= 1/2` is false (p = 0.6, k2 = 2 -> b = 0.6) |
| `funm` | `blas_impl/funm.rs:76` (`Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync`), `ref_impl_matfun_funm_slice_f` `:1098-1148`, `matfun/funm.rs:14-58`, SciPy `funm` `_matfuncs.py:696-790` | Closure dtype per scalar type; Parlett recurrence; defective silent (`[[e, 0], [0, e]]` asserted); no domain error (`ln(0) = -inf` asserted); `_maybe_real` thresholds; SciPy prints with `disp=True`, returns `(F, err)` with `disp=False`. **M1**: `:43-44` says the closure is applied to off-diagonal blocks; `parlett_recurrence` calls `func` on the diagonal only (`:25-28`) |
| `MatrixFunctionResult` | `traits_def.rs:1408-1517`, `ref_impl_matfun_stack_f:1347-1377` (whole-stack arm), `funm.rs:52-58` (`maybe_real`) | Arms, dtype rule, fresh/device-order layout, per-family branch rules (incl. S1 fmp fallback), whole-stack `Complex` with `im = 0`, `into_complex` infallible / `into_real` `InvalidValue` on the real-input impl only (`T: ComplexFloat<Real = T>`), `#[non_exhaustive]`. Low: `:1414` "the two arms differ in dtype" is unconditional (L6) |
| `src/lib.rs`, `prelude.rs`, `prelude_dev.rs` headers | `lib.rs:17-24` (`faer_impl` gated on `faer`), facade `rstsr/src/prelude.rs:3-5,36-38,132-134,172-178` (`rstsr::prelude::linalg`, `rt::linalg`) | Accurate; module rows `done, P3-L3` |
| `src/ref_impl_blas.rs`, `src/faer_impl/mod.rs` headers | `prelude.rs` does not export `ref_impl_blas`; `faer_impl` child list | Accurate ("most families" holds: `matrix_power`, `matrix_rank`, `norm` live in `blas_impl`). Optional: `batch` is a helper, not a family (L7) |
| Cheatsheet QR triad | SciPy `qr` modes `['full','qr','r','raw','economic']` (runtime `mode='complete'` raises), NumPy `complete` (3,3)/(3,2) and deprecated `full`=`reduced`, Array API `Literal["reduced","complete"]`, Rust test `qr_complete` shapes `[3,3]`/`[3,2]`, parity block id `qr_complete` | Correction right; all three artifacts touched; parity script prints the block |
| Extension page `ldl` bullet | CUDA `ldl.rs:3-4` (`?SYTRF`/`?HETRF`), `sytrf.rs:31,315,322` (no `xhetrs` import), `solve_symmetric.rs:17-21`, `sysv.rs:38-39,103,192` (`xhetrf_factor` + `hetrs_solve`), `ldl.md:64`, `solve_symmetric.md:82` | `Xhetrf` for `ldl`, `Xhetrs` for `solve_symmetric` is the correct mapping |
| `doc_coverage.csv` | 38 family rows = 38 dispatch traits (36 + `FractionalMatrixPowerAPI` + `SolveTriangularAPI`), 38 `include_str!` anchors <-> 38 `src/docs/*.md`, 0 empty `[]` docs rows, `type:MatrixFunctionResult` done | All 38 families `done`; linked rows consistent; `O0` labels match the no-`# Call forms` pages |
| `linalg_differences.md` | 5 new entries, cited test names all exist | **M3** registry not synced with S2/S3; **L1** `sinm` half-sum |
| `PHASE3-L3-NOTES.md` | §5 against scouts' maintainer items and `PHASE3-DECISIONS` | **M4**, **M5** logging gaps |

## 4. Findings

### Medium

**M1. `src/docs/funm.md:43-44`** - the closure is not applied to the
off-diagonal blocks.

> "- `f`: the scalar function, applied to the complex eigenvalues and to the
> off-diagonal blocks of the Schur form."

`parlett_recurrence` (`rstsr-blas-traits/src/matfun/funm.rs:25-28`) calls
`func` on the diagonal entries only; every superdiagonal entry is the divided
difference `s / (t_jj - t_ii)` built from those diagonal values (`:29-45`), and
the closure never sees an off-diagonal value (SciPy's `_funm_loops` is the
same). The page's own `# Numerical notes` (`:165-170`) describes the recurrence
correctly, so the parameter bullet is the outlier. A reader may expect `f` to
be called on (and to be allowed to reject) off-diagonal values.

Fix: "- `f`: the scalar function, applied to the complex eigenvalues (the
diagonal of the Schur form); the off-diagonal entries follow from the Parlett
divided-difference recurrence and do not call `f`."

**M2. `src/docs/fractional_matrix_power.md:5-6`** - `|b| <= 1/2` is not
what the split guarantees.

> "A fractional `p` evaluates `A^a · A^b` with `a + b = p` and `|b| <= 1/2`,
> where `a` is the floor or the ceil of `p`, chosen by the `svdvals` condition
> estimate"

The choice (`ref_impl_blas.rs:1178-1186`, SciPy `_matfuncs_inv_ssq.py:687-696`)
takes `floor(p)` whenever `p1 * k2^(1-p1) <= -p2 * k2`, i.e. for every
condition number `k2 >= (p1/(1-p1))^(1/p1)`: `p = 0.6` with `k2 = 2` already
gives `b = 0.6`, and `p = 0.75` with `k2 = 1000` gives `b = 0.75`. The bound is
only true when the condition estimate picks the ceil. The sentence is inherited
from the source comments (`ref_impl_blas.rs:1150-1151`,
`blas_impl/fractional_matrix_power.rs:9`), which are out of scope.

Fix: "A fractional `p` evaluates `A^a · A^b` with `a + b = p` and
`-1 < b < 1`, where `a` is the floor or the ceil of `p`, chosen by the
`svdvals` condition estimate so that the inverse scaling and squaring on the
Schur form converges." (Leave the two source comments for the logged
`blas_impl`/`ref_impl_blas` cleanup.)

**M3. `tests/tracking/linalg_differences.md:525-526, :536-537, :546-547`** -
the registry was not updated with the writer's S2/S3 page fixes, so it now
contradicts the pages.

- `:525-526`: "RSTSR reports a singular slice as an `InvalidValue` error
  instead of returning a non-finite result". SciPy returns finite values for a
  singular input: the exact-zero diagonal is replaced by `1e-20` (runtime,
  SciPy 1.18.1: `logm(diag(0, 1))` gives `-46.05` on the zero entry, with
  `LogmExactlySingularWarning`), which is exactly what `logm.md:188-192` now
  says.
- `:536-537`: "falls back to `funm` for a singular matrix with `t >= 0`, and
  returns an array filled with `NaN` for a singular matrix with `t < 0`". The
  `NaN` fill is reached only for a fractional `t` (`_matfuncs_inv_ssq.py:670-673`
  dispatches an integer `t` to `matrix_power`, which raises); an integer
  singular `t >= 0` is the identity or zero, not the `funm` fallback.
  `fractional_matrix_power.md:195-198` states the scoped version.
- `:546-547`: "instead of returning `NaN`" carries the same unscoped contrast.

Fix: `:525-526` -> "RSTSR reports a singular slice as an `InvalidValue` error
instead of substituting `1e-20` for an exactly zero diagonal and warning, and
it publishes no error estimate."; `:536-537` -> "... falls back to `funm` for
a singular matrix with a fractional `t >= 0`, returns an array filled with
`NaN` for a singular matrix with a fractional `t < 0`, and for an integer `t`
goes through `numpy.linalg.matrix_power`, which raises"; `:546-547` -> "...
instead of returning `NaN` (fractional power) or raising through
`matrix_power` (integer power)".

**M4. Runtime hazards surfaced by the scouts are not logged** (task rule:
runtime fixes are not demanded, but must be logged). `PHASE3-L3-NOTES.md` §4-5
logs U2/U3/U4 but omits:

- `rstsr-blas-traits/src/matfun/inv_ssq.rs:114` (`while max_dev > seven`) and
  `:172` (`while m.is_none()`): unbounded loops that do not terminate when a
  Schur diagonal entry is `inf` (first loop: `sqrt(inf)` forever) or `NaN`
  (second loop: every `<=` test is false, `tri_sqrt` is repeated forever).
  They are reached from `logm` and from the fractional `fractional_matrix_power`
  remainder path; `schur_is_singular_*` only tests exact zero
  (`ref_impl_blas.rs:881-930`), so a non-finite slice is not rejected. The
  pages say only "No finite check is performed: a non-finite input reaches the
  driver" (`logm.md:171`, `fractional_matrix_power.md:179`), which is true but
  does not tell the reader that the call may not return. Static trace only
  (`l3-scout-b` §logm, "Non-finite"); no run was made.
- `rstsr-blas-traits/src/matfun/funm.rs:52-58` and `ref_impl_blas.rs:1143-1144`:
  the `im_max` fold uses `Float::max`, which ignores NaN, so a result with NaN
  imaginary parts can be reported `Real`, while SciPy's `_maybe_real` uses
  `np.allclose` and keeps it complex (`_matfuncs.py:92-93`, `_maybe_real`). Contradicts
  "everywhere negligible" (`funm.md:173-175`, `traits_def.rs:1431-1432`) on
  non-finite results only.

Fix: add both to `PHASE3-L3-NOTES.md` §5 (and to the decision log's runtime
list) as runtime issues for maintainer triage. Optional one-sentence
conservative note at `logm.md:171` / `fractional_matrix_power.md:179`: "a
non-finite input is not rejected, and the inverse scaling and squaring may not
converge on it."

**M5. The L2 stale-comment cleanup assigned to L3 was neither done nor
logged.** `PHASE3-DECISIONS.md:107` assigns "stale eig/SVD source comments: L3
documentation-only cleanup where applicable" to L3 (L2 review R6,
`PHASE3-L2-SEMANTIC-REVIEW.md:332-336`). All are still present in the tree:
`blas_impl/eig.rs:17-19` (SciPy real cast), `:35-39` (owned input "may be
overwritten"), `ref_impl_blas.rs:387-389` (same), `blas_impl/svd.rs:13-15`,
`svdvals.rs:13-15` ("factored in place"), `blas_impl/schur.rs:15` and
`ref_impl_blas.rs:618-620` ("sits on the diagonal of `T` ... 2x2 blocks", the
L2 M1 inaccuracy). The L3 notes log only the eleven `blas_impl` matfun module
comments (`:119-123`). The same class sits in the file L3 did touch:
`ref_impl_blas.rs:1322-1324` and `:1526-1527` say "the in-order owned input is
consumed as the scratch" while every matfun path only takes `.view()` of the
converted buffer (the new pages and `doc_*_ownership_openblas` tests say the
input is only read).

Fix (bounded, either is acceptable): edit the two `ref_impl_blas.rs` item
comments (`:387-389`, `:618-620`, `:1322-1324`, `:1526-1527`) and the four
`blas_impl` comments, or extend `PHASE3-L3-NOTES.md` §5 and
`PHASE3-DECISIONS.md` with an explicit deferral naming the seven locations and
the reason, so the assignment is not lost at hand-off.

### Low

**L1. `src/docs/sinm.md:87`** - "A complex input keeps its dtype and takes the
half-sum form": the complex `sinm` is the half-difference `-0.5 i (expm(i A) -
expm(-i A))` (`sinm.md:5-6`, `ref_impl_blas.rs:1608-1610`, SciPy
`_matfuncs.py:522`). Fix: "takes the two-evaluation form" (or "half-difference
form"). Same slip in `linalg_differences.md:474-475`, which attributes "the
half sums" to both `cosm` and `sinm`.

**L2. `src/docs/tanhm.md:147-148`** - "A cosine that is only close to
singular" should be "A hyperbolic cosine that is only close to singular".

**L3. `src/docs/sqrtm.md:161-162`** - "A singular positive semidefinite matrix
keeps its value" reads as "the result equals the input". Fix: "still has a
root, which is returned (`sqrtm([[4, 0], [0, 0]])` is `[[2, 0], [0, 0]]`)".

**L4. `src/docs/sqrtm.md:182-183`, `src/docs/logm.md:184-185`** - "SciPy
returns the root/logarithm as an array that is real or complex according to
the input" is ambiguous: SciPy 1.18.1 is data-dependent, not dtype-dependent
(runtime: `sqrtm(diag(1, -4, 9))` is `complex128`, `sqrtm(rotation)` and
`logm(rotation)` are `float64`, `logm(diag(-1, 2))` is complex;
`_maybe_real` for `logm`, `recursive_schur_sqrtm` for `sqrtm`), which is the
rule of the two arms. Fix: "real when every value is real and complex
otherwise, the rule of the two arms".

**L5. `src/docs/tanm.md:145-147`** - the near-`pi / 2` sentence is a probe-only
observation (`L3-DOCODE-A.md:709`), not asserted by any draft test, unlike the
neighbouring singular-cosine and rotation statements. Either pin it (two
lines in `doc_tanm_refusals_openblas`: `tanm(diag(FRAC_PI_2, 0))` is
`Ok` with a finite `1.6e16` entry) or drop the clause.

**L6. `src/traits_def.rs:1414-1415`** - "The two arms differ in dtype" is
unconditional, while `:1434-1435` and `:1456-1457` correctly say both arms
share the dtype for a complex input. Fix: "For a real input the two arms
differ in dtype: ...".

**L7. Cosmetic, optional.** "`DeviceCpuSerial` implements none of it" on the
eleven pages (-> "does not implement it"); `linalg_differences.md:495-496`
"raises a `LinAlgWarning`" (-> "warns with"); `src/faer_impl/mod.rs:3-5` could
name `batch` as a shared helper; `funm.md` `# Panics` could add "a panic
inside `f` propagates"; the eleven pages say only "the feature of the device
in use" where `schur.md:16` names "`linalg` and `openblas`" for the same
CPU-BLAS-only scope (consistent with the accepted `det`/`inv`/`eig` pages, so
not required).

## 5. What was confirmed correct (summary)

- **Call forms**: `expm(a)` etc. and the tuple forms `funm((a, f))`,
  `fractional_matrix_power((a, p))` with `p: T::Real` and the closure over
  `Complex<T::Real>` + `Send + Sync` (`blas_impl/funm.rs:76`,
  `fractional_matrix_power.rs:55-58`). All eleven are O0 pages with no
  `# Call forms` section, matching the CSV labels.
- **Ownership/scratch**: every path calls `overwritable_convert_with_order`
  and then only `.view()`s the converted buffer; outputs are `zeros_f` /
  `tensor_from_col_major_f` / `back_transform_f` fresh tensors. The fmp
  integer path copies first (`a.view()` at `blas_impl/fractional_matrix_power.rs:68-70`)
  before the in-place `matrix_power`. `doc_*_ownership_openblas` pin the
  read-only treatment for ref/view/mut/owned, in order and off order, for the
  fractional and the integer fmp paths, and the fresh output pointer.
- **Stack/order**: matrix axes last under RowMajor and first under ColMajor;
  the paired `[3, 2, 2].c()` / `[2, 2, 3].f()` examples hold the same three
  matrices and the `doc_*_stack_orders_openblas` tests (63 batch-A + the four
  writer-added batch-B ones) assert the shapes and the slice prints.
- **Arm rules**: `sqrtm_keep_real`, `logm_keep_real`/`fmp_keep_real` (both
  `!has_2x2 && no negative real eigenvalue`) and the per-slice `maybe_real`
  fold produce exactly the documented arms; the stack goes `Complex` when any
  slice does, with `im = 0` elsewhere (`ref_impl_blas.rs:1347-1366`). Zero
  size returns the empty arm of the input dtype (`:1306-1318`).
- **Conversions**: the impl at `traits_def.rs:1478-1517` exists for
  `T: ComplexFloat<Real = T>` only, `into_complex` is infallible,
  `into_real` returns `InvalidValue` on the `Complex` arm (asserted with the
  doubled-payload body in the tests; no message text is published, U7).
- **Device matrix**: `linalg_auto_impl/<family>.rs` symlinks exist in the six
  CPU BLAS crates for all eleven families; no CUDA/HIP source mentions a
  matrix function (the only `expm` hits are the scalar `expm1`); Faer and
  `DeviceCpuSerial` have no impl, so the anchors fail at compile time.
- **SciPy accordance** (source `dcd143708c` + runtime 1.18.1): signatures
  `expm(A)`, `logm(A)`, `sqrtm(A)`, `fractional_matrix_power(A, t)`,
  `funm(A, func, disp=True)`; `tanm`/`tanhm` compose over `solve` (finite
  check) while `sinm`/`cosm`/`sinhm`/`coshm` do not; size-1 `ndim < 2`
  inputs return `1 x 1`; batched inputs are accepted with trailing matrix
  axes (and leading-dim broadcast) for all eleven; `sqrtm` warnings; `logm`
  singular substitution; `funm` prints rather than warns.
- **Displayed output**: every `// ` output block of the eleven pages is
  contained in an `assert_eq!` string literal of the matching `doc_draft`
  file (mechanical check, 0 unasserted blocks); the hidden `# assert` lines
  match the tests; 108 doctests = 3 per page; `doc_draft` 402 = 294 + 108.
- **Facade**: QR `mode="full"` (SciPy) vs `mode="complete"` (NumPy/Array API)
  correction with the three artifacts in sync; `ldl`/`solve_symmetric`
  `Xhetrf`/`Xhetrs` mapping matches the CUDA builders and the linalg pages.
- **Tracking**: 38/38 family rows `done`; `type:MatrixFunctionResult` and the
  five module rows `done, P3-L3`; `_f` and trait rows carry the anchor title
  and a `See also` pointer; `rustfmt` and `git diff --check` clean.

## 6. Commit verdict

Commit after M1-M5. M1-M3 are bounded page/registry wording fixes that keep
every test and example unchanged; M4-M5 are notes/decision-log entries (with
an optional one-sentence page note and optional comment edits). The Low items
may ride along or follow. No runtime, export, Cargo or CI change is requested.

## 7. Delta re-review (2026-12-19 03:40, after the consolidated fix pass)

Read-only again (`git diff`, `cargo fmt --all -- --check` clean, `git diff --check`
clean, the displayed-output script re-run; no cargo build/test). Scope: the exact
changes of the fix pass and immediate regressions only.

### 7.1 Every requested fix is in place and correct

- **M1** `src/docs/funm.md:46-48`: `f` is applied to the complex eigenvalues
  (the diagonal); the off-diagonal entries follow from the Parlett
  divided-difference recurrence and do not call `f`. Matches
  `matfun/funm.rs:25-45`.
- **M2** `src/docs/fractional_matrix_power.md:5-7`: `-1 < b < 1`, chosen by the
  condition estimate.
- **M3** `tests/tracking/linalg_differences.md:516-531, :539-545, :552-555`:
  `logm` contrasts the `1e-20` substitution and warnings (not a "non-finite
  result"); the `NaN` fill is scoped to a fractional `t`, an integer `t` goes
  through `matrix_power` "which raises for a singular matrix with a negative
  exponent" (runtime SciPy 1.18.1: `fractional_matrix_power(zeros, -2)` and
  `-1` raise `LinAlgError`, `-0.5` gives `NaN`, `0.5`/`1.5` give `0`).
- **M4** `PHASE3-L3-NOTES.md:124-136`: the two `inv_ssq.rs` unbounded loops
  (static trace, "the call then does not return") and the `maybe_real` NaN
  fold are logged as runtime issues; the pages keep the conservative sentence
  (optional note not taken, acceptable).
- **M5** comment-only cleanup verified mechanically: in the 16
  `src/blas_impl/*.rs` files, `src/ref_impl_blas.rs` and `src/traits_def.rs`,
  **0 changed lines are non-comment** (outside the `duplicate!` doc-attribute
  rows), no new intra-doc link or code fence was added (the only link on a
  touched line, `[`eig`](crate::linalg_auto_impl::eig)` in `eigvals.rs`, is
  pre-existing), longest added comment line 97 columns, and
  `PHASE3-L3-NOTES.md:119-123, :234-256` records it. The new wording was
  checked against the reviewed pages and the source: `eig` owned input is
  copied (`to_dyn(&self) -> TensorView`, `rstsr-core/src/tensor/manipulation/into_dim.rs:226`;
  `eig.md:64-73`), mutable in-order input is scratch; `svd`/`svdvals` never
  written (`svd.md:55`); `schur` 1x1/2x2 block sentence (`schur.md`,
  `ref_impl_blas.rs:618-621`); the matfun owned form passes `view_mut()`
  (`blas_impl/{expm,sqrtm,logm,funm,fractional_matrix_power,sinm}.rs` rows), so
  "reused as the converted buffer, only its view is read" (`ref_impl_blas.rs:1323-1326`)
  is accurate; `fmp` tuple form and complex-input conversion scope correct.
- **L1-L7**: `sinm.md:90` half-difference (registry `:475-477` carries both
  formulas); `tanhm.md:150-151`; `sqrtm.md:164-168`; `sqrtm.md:185-187` /
  `logm.md:187-190` data-dependent SciPy rule (registry `:496-497`);
  `tanm.md:148-149` / `tanhm.md:150-151` drop the probe-only `pi / 2` example
  ("merely close to singular is not detected as such" is the GESV exact-pivot
  rule); `traits_def.rs:1414-1417` and both variant summaries (`:1472-1479`)
  qualified by input dtype; "does not implement it" on the eleven pages;
  example device and `linalg`/`openblas` features named on all eleven
  (`expm.md:14-15`); `funm.md` Panics "A panic inside `f` propagates";
  `faer_impl/mod.rs:3-6` names `batch`; registry "warns with a
  `LinAlgWarning`" (`:498`).
- **Readability items** cross-checked: Kimi M1 = L6 above; Kimi N1
  `src/prelude.rs:4` now cites `EighAPI`, `SVDAPI` (both exported; `ExpmAPI`
  is indeed the one dispatch trait missing from `rstsr_traits`, 37/38,
  logged at notes `:112-116`, export unchanged).

### 7.2 No regression found

- Displayed output: 74 `// ` output blocks over the eleven pages, 0 unasserted
  against `assert_eq!` literals of the matching `doc_draft` file; 3 rust
  blocks per page (doctest count stays 33 for L3); `tests/doc_draft.rs`
  wiring unchanged (38 modules); 108 `doc_` tests unchanged.
- `doc_coverage.csv`: 38 family rows, 0 `todo`/`partial`, the
  `type:MatrixFunctionResult` and five module rows `done, P3-L3`.
- `rustfmt --all --check` and `git diff --check` clean. The cleaned
  `blas_impl/*.rs` files are symlinked into the six CPU BLAS crates
  (`linalg_auto_impl/`), so their module docs are compiled there; the change
  is comment-only with no new link or fence, so the device crates' rustdoc
  cannot regress from it (the writer's gates did not re-run a device crate's
  `cargo doc`; not required for a comment-only edit).

### 7.3 Leftovers (Low, non-blocking)

- `src/blas_impl/sqrtm.rs:20-22`: the new lead "A singular matrix still has a
  root, which is returned" overclaims (the sentence's own
  `[[0, inf], [0, 0]]` example has no root), and "raises the diagonal entries
  that have no root to `inf`" names the wrong entry: the kernel writes the
  `(0, 1)` entry (`matfun/sqrtm.rs:31-32`, `:78-79`; scout B's remark, not
  applied). `:2` still cites "SciPy's `_sqrtm`" (stale name).
- `src/blas_impl/fractional_matrix_power.rs:9` and `src/ref_impl_blas.rs:1152`
  still carry `|b| <= 1/2` (M2 was applied to the page only).
- `blas_impl/{expm,sinhm,coshm,tanhm}.rs`: "every slice is copied into the
  kernel's own buffers" - the kernel reads the slice buffer directly
  (`ref_impl_blas.rs:1486-1492`); only the `i A` of `sinm`/`cosm`/`tanm` is a
  fresh copy. The stated consequence (only read, fresh output) is right.
- Trajectory notes: `PHASE3-L3-NOTES.md:82-84` (§3) and `:200-202` (§8) still
  say the `blas_impl` comments "were not edited", contradicting §5/§9;
  `PHASE3-DECISIONS.md:141-142` still says they are "logged for final
  comment-only cleanup", and its L3 runtime list (`:132-139`) omits the two
  M4 items that the notes `:124-136` record.

### 7.4 Delta verdict

**No Critical, Major or Medium blocker remains. Commit-ready.** The leftovers
in 7.3 are non-rendered comments and trajectory-log wording; they can ride
along or follow. (Context only, already assigned elsewhere: the workspace
clippy CI job `clippy.yml:40` runs `--all-targets --all-features -D warnings`,
which includes the `doc_draft` target, so the logged 66 style errors must be
cleaned before a PR-level clippy gate, as the lead already plans.)

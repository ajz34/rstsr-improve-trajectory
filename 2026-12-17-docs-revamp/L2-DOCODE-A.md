# L2-DOCODE-A: `doc_draft` evidence for `eig`, `eigvals`, `EigResult`, `EigSide`, `Homogeneous`

Status: draft tests written and passing; report ready for the L2 writer. No `src/`,
Cargo, tracker, or sibling `doc_draft` file was modified.

- Scope files (all under `rstsr/rstsr-linalg-traits/tests/doc_draft/`):
  `eig.rs` (21 tests), `eigvals.rs` (17 tests). Total: **38 tests**.
- Command run (exact):
  `cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l2a --release --features faer -- --test-threads=1 --nocapture`
- Result: `test result: ok. 38 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
  No compiler warning came from either test module; the only warning is the
  pre-existing build-script notice `RSTSR_DEV set but libopenblas was not found...`.
  Two consecutive runs produced identical test stdout (§6).
- Devices exercised: `DeviceFaer` and `DeviceOpenBLAS`, under both `RowMajor` and
  `ColMajor` default orders. CUDA/HIP and the other CPU-BLAS devices were not
  runnable/not run (source inspected for CUDA/HIP, see §7).
- Test conventions:
  - every tensor value printed in the tests is also asserted as an exact
    `Display`/`Debug` string (`assert_eq!(format!("{x}"), "...")` or an equivalent
    string comparison on the printed `String`); every numerical claim also has a
    shape-checked `rt::allclose` or invariant check. `assert_allclose!` compares
    shapes first because `rt::allclose` broadcasts;
  - residual checks use `rt::allclose(..., Some(1e-12))` = **relative tolerance
    1e-12 with the default absolute tolerance 1e-8**; f32 residuals use `Some(1e-5)`;
    unit-column checks are explicit absolute checks at `1e-12`;
  - eigenvector signs/phases/entries are never pinned except for diagonal inputs
    whose eigenvectors are fixed by the matrix; general inputs are checked by
    residual and unit-column invariants;
  - runtime-error tests print the stable message body (the primary message plus
    its ` : ` assertion detail) with the `src/file.rs:line: Error::Variant : `
    prefix stripped and assert that body exactly. The full `Display` prefix is
    shown separately in §1.5;
  - deterministic inputs only (`rt::asarray` explicit vectors).
- Evidence labels: **asserted** = printed and exact-string asserted in the draft
  tests; **probe** = additional observation from temporary probes that is *not*
  pinned by the draft tests (do not copy a probe-only display into a docstring
  without re-checking); **not exercised** = documented behavior not covered by a
  runtime test.

## 0. At a glance

| Family | Accepted call forms (semantic) | Result | Faer | CPU BLAS (`DeviceOpenBLAS` run) |
| --- | --- | --- | --- | --- |
| `eig` | `eig(a)`; `eig((a, side))` where `side` is `EigSide`, `"none"\|"left"\|"right"\|"both"`, or `FlagSide::L/R`; `eig((a, Homogeneous))`; `eig((a, side, Homogeneous))`; and the same four patterns with `b` after `a`: `eig((a, b))`, `eig((a, b, side))`, `eig((a, b, Homogeneous))`, `eig((a, b, side, Homogeneous))` | `EigResult<W, Option<VL>, Option<VR>>`; `W` has shape `[..., N]` (`RowMajor`) / `[N, ...]` (`ColMajor`), or `(..., 2, N)` / `(2, N, ...)` under `Homogeneous`; a present block has the shape of `a` (generalized: of the broadcast batch) | `eig(a)` only: standard, right block, read-only or owned; **no** side slot, generalized, `Homogeneous`, or mutable form | every form; `&`, view, `TensorMut`, owned inputs exercised (full 16-combination ownership matrix on plain and generalized forms; see §1.3); off-order mutable is copied and **not** written back; output never aliases input |
| `eigvals` | `eigvals(a)`; `eigvals((a, Homogeneous))`; `eigvals((a, b))`; `eigvals((a, b, Homogeneous))` | `Tensor<Complex<T::Real>, _, D>`; same shape rules as `eig`'s `eigenvalues`; no side slot (always `EigSide::None`) | `eigvals(a)` only: standard, read-only or owned; no generalized, `Homogeneous`, or mutable form | every form; same ownership/scratch rules as `eig` |

Dtype and order (all asserted where noted):

- real `f64` → `Complex<f64>` (`num_complex::Complex<f64>`); real `f32` →
  `Complex<f32>` (`num_complex::Complex<f32>`); complex `c64` → `Complex<f64>`;
  the spectrum is always complex (`doc_eig_standard_faer`,
  `doc_eig_f32_both`, `doc_eig_complex_faer`, `doc_eigvals_*`).
- the spectrum is **not sorted**: `diag(3, 1, 2)` gives `[ 3+0i 1+0i 2+0i]` on
  Faer `eig` and on both devices' `eigvals`; generalized `[[2,1],[0,3]]` against
  `diag(1,2)` gives `[ 2+0i 1.5+0i]` (descending) on OpenBLAS.
- no Faer-vs-OpenBLAS order difference was observed on any tested input. The
  docs should say that no cross-device order is guaranteed, not that the two
  backends order things differently.

`EigResult` / `EigSide` / `Homogeneous` helper types (details in §3):

| Item | Behavior asserted | Test |
| --- | --- | --- |
| `EigResult` fields | `eigenvalues`, `left`, `right` public; `left`/`right` are `Some` exactly for requested sides, `None` otherwise; `left` is always `None` on Faer | all side tests; `doc_eig_standard_faer` |
| `(W, VL, VR)` | converts in both directions and preserves field order | `doc_eig_result_conversions_openblas` |
| `(W, T)` | takes the single present block (left or right); panics if both or neither side is present | `doc_eig_result_conversions_openblas` |
| `(W, T, T)` | returns `(eigenvalues, left, right)`; panics unless both sides are present | `doc_eig_result_conversions_openblas` |
| `EigSide` | default `Right`; `wants_left`/`wants_right` table; parses all four spellings; rejects other strings with `InvalidValue`; `FlagSide::L/R` maps to `Left`/`Right`; `#[non_exhaustive]` | `doc_eig_side_type` |
| `Homogeneous` | unit struct; `Debug` prints `Homogeneous`; `Default` equals itself; pair is `(alpha, beta)` on the matrix-axis pair | `doc_eig_side_type`, `doc_eig_homogeneous_*` |

## 1. `eig`

### 1.1 Forms exercised and source facts

- **Tests (21)**, in `eig.rs`:
  `doc_eig_standard_faer`, `doc_eig_diagonal_faer`, `doc_eig_complex_faer`,
  `doc_eig_complex_openblas`, `doc_eig_complex_nan_openblas`,
  `doc_eig_f32_both`, `doc_eig_homogeneous_openblas`,
  `doc_eig_homogeneous_stacks_openblas`, `doc_eig_generalized_openblas`,
  `doc_eig_generalized_homogeneous_openblas`,
  `doc_eig_generalized_ownership_openblas`, `doc_eig_ownership_openblas`,
  `doc_eig_side_forms_openblas`, `doc_eig_side_type`,
  `doc_eig_result_conversions_openblas`, `doc_eig_stack_orders_faer`,
  `doc_eig_stack_orders_openblas`, `doc_eig_static_dims_both`,
  `doc_eig_zero_size_both`, `doc_eig_refusals_faer`,
  `doc_eig_refusals_openblas`.
- **Call forms exercised**: bare `eig(a)` on both devices; `(a, EigSide)`,
  `(a, &str)`, `(a, FlagSide)`, `(a, Homogeneous)`, `(a, EigSide, Homogeneous)`
  on OpenBLAS; generalized `(a, b)` and `(a, b, side)` / `(a, b, Homogeneous)` /
  `(a, b, side, Homogeneous)` on OpenBLAS; `eig_f` for valid and refused inputs.
- **Input kinds exercised**: `&Tensor` (read-only), `.view()`, owned `Tensor`,
  `.view_mut()` (both in-order and off-order layouts), a transposed read-only
  view, and all 16 `(a, b)` ownership combinations for the generalized form.
- **Matrix axes**: trailing two axes under `RowMajor`, leading two under
  `ColMajor`; remaining axes are the batch. Stacks `[2, 3, 3]` (RowMajor) and
  `[3, 3, 2]` (ColMajor) hold the same two matrices.
- **Shapes/dtypes exercised**: 2×2 and 3×3, diagonal/triangular/general/rotation/
  irreducible complex; `f64`, `f32`, `Complex<f64>`; RowMajor/ColMajor stacks;
  broadcast `a` stack vs single `b` and single `a` vs `b` stack; static-dim
  `Ix2`/`Ix3` inputs; 0×0 and empty batches `[0,2,2]` / `[2,2,0]`; non-square,
  1-D and 0-D refusals.
- **Implementations inspected**: Faer `faer_impl/eig.rs` (standard, right block
  only; unit-norm rescale; `faer_impl/batch.rs` for the `< 2` dims check);
  CPU BLAS `blas_impl/eig.rs` + `ref_impl_blas.rs`; generated per-device
  `crates-device/rstsr-openblas/src/linalg_auto_impl/eig.rs`; CUDA
  `crates-device/rstsr-cuda/src/linalg/func_impl/eig.rs` and
  `ref_impl_blas.rs::ref_impl_eig_nd_f`; HIP `src/linalg` is a symlink to the
  CUDA `linalg` tree.
- **Faer limits**: no side slot, no generalized form, no `Homogeneous`, no
  mutable input. These are compile-time errors (E0277/E0061), not runtime
  refusals; exact evidence in §5.
- **CUDA/HIP source fact (not run)**: `ref_impl_eig_nd_f` asserts
  `b.is_none() && !matches!(side, EigSide::Left | EigSide::Both)` as its first
  operation (before any conversion or shape check), with `UnImplemented` and
  message `"{entry}: generalized and left/both-sided problems are not
  implemented on {BACKEND}"`. This matches the doc claims "refused at run time
  with `UnImplemented`, before any conversion and also for an empty input".
  Standard `Right`/`None`, with or without `Homogeneous`, is routed to the
  device `GEEV` implementation. `DeviceHip` shares the same code by symlink.
  Not runtime-verified here.
- **Cross-device generalized pair**: the public BLAS tuple impls require both
  matrices on the same `DeviceBLAS` type; putting `a` on Faer and `b` on
  OpenBLAS is a compile error E0277 (probed). In the facade only one CPU-BLAS
  device is aliased as `DeviceBLAS` at a time, so the runtime
  `DeviceMismatch` branch at `ref_impl_blas.rs:417` (`"{entry}: a and b are on
  different devices"`) was not reachable in these tests. See §1.5.

### 1.2 Exact outputs asserted

The complete stdout is in §6; this list indexes the displays that matter for
docstrings. All entries below are **asserted** unless marked probe.

**Standard 2-D (Faer and OpenBLAS)**

- `TRI2 = [[2, 1], [0, 3]]`: `eig` / `eigvals` → `[ 2+0i 3+0i]`; `w` shape
  `[2]`, `v` shape `[2, 2]`. Faer: `left` absent, `right` present; OpenBLAS bare:
  same. Faer `eig_f(&TRI2)` agrees; the OpenBLAS fallible form is asserted on the
  generalized pair (`eig_f((&TRI2, &B2))`).
- `DIAG2 = diag(2, 5)`: → `[ 2+0i 5+0i]`; Faer `(W, T)` right block is the
  canonical basis:

  ```text
  [[ 1+0i 0+0i]
   [ 0+0i 1+0i]]
  ```

- `DIAG312 = diag(3, 1, 2)`: Faer `eig` → `[ 3+0i 1+0i 2+0i]` (not sorted);
  both devices' `eigvals` → the same string.
- `ROT2 = [[0, -1], [1, 0]]`: → `[ 0+1i 0-1i]` (Faer `eig`/`eigvals`,
  OpenBLAS `eigvals`; OpenBLAS `eig` probe agrees).
- `GEN2 = [[1, 2], [3, 4]]`: OpenBLAS `eig` and both devices' `eigvals` →
  `[ -0.3722813232690143+0i 5.372281323269014+0i]` (Faer `eig` probe agrees in
  display).
- f32 `diag(2, 5)` on both devices → `[ 2+0i 5+0i]`; eigenvalue dtype
  `num_complex::Complex<f32>`; f32 residual passes at `Some(1e-5)`.
- Complex `C = [[1+i, 1], [0, 2-i]]`: `eig` (Faer standard, OpenBLAS standard)
  and `eigvals` → `[ 1+1i 2-1i]`; eigenvalue dtype
  `num_complex::Complex<f64>`.
- Complex generalized `C` against `B = diag(1, 2)` (OpenBLAS): →
  `[ 1+1i 1-0.5i]`; `eig` with `EigSide::Both` has both blocks, `eigvals` agrees.

**Generalized real (OpenBLAS)**

- `TRI2` against `B2 = diag(1, 2)`: → `[ 2+0i 1.5+0i]`; `a`, `b` untouched;
  `EigSide::Both` gives left/right shapes `[2, 2]` and pointer-distinct blocks.
- `diag(2, 6)` against `diag(4, 2)`: → `[ 0.5+0i 3+0i]`; right block is the
  canonical basis.
- `A = [[1, 2], [3, 4]]` against `B = diag(2, 1)`: →
  `[ -0.2122144504490262+0i 4.712214450449024+0i]` (mutable/owned/off-order
  spectra).
- broadcast, RowMajor: `a` stack `[2,2,2]` (`TRI2`, `[[4,1],[0,6]]`) with single
  `b = diag(1,2)` → `w` `[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]`, shapes
  `w [2, 2]`, `right [2, 2, 2]`.
- broadcast, RowMajor: single `a = TRI2` with `b` stack
  `[diag(1,2), diag(2,4)]` → `w` `[[ 2+0i 1.5+0i]\n [ 1+0i 0.75+0i]]`, shapes
  `[2, 2]` / `[2, 2, 2]`.
- broadcast, ColMajor: `a` stack `[2,2,2]` in F-order with single `b` → `w`
  `[[ 2+0i 4+0i]\n [ 1.5+0i 3+0i]]`, `right [2, 2, 2]`.
- static generalized: `a Ix2` + `b Ix2` → `w: Tensor<_, _, Ix1>` `[ 2+0i 1.5+0i]`;
  `a Ix3` stack + `b Ix2` → `w: Tensor<_, _, Ix2>`
  `[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]`.

**Stacks (standard, both devices)**

- RowMajor `[2, 3, 3]` (matrices `[[2,1,0],[0,3,1],[0,0,4]]` and `diag(5,6,7)`):
  `w` = `[[ 2+0i 3+0i 4+0i]\n [ 5+0i 6+0i 7+0i]]`, shape `[2, 3]`;
  right block shape `[2, 3, 3]`. Per-slot `w`:
  `[ 2+0i 3+0i 4+0i]`, `[ 5+0i 6+0i 7+0i]`.
- ColMajor `[3, 3, 2]` (same matrices, F-order): `w` =
  `[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]`, shape `[3, 2]`; right block
  shape `[3, 3, 2]`. Per-batch `w`: `[ 2+0i 3+0i 4+0i]`, `[ 5+0i 6+0i 7+0i]`.
- Matrix display per slot: `[[ 2 1 0]\n [ 0 3 1]\n [ 0 0 4]]`.

**`Homogeneous` standard and generalized (OpenBLAS)**

- standard `TRI2`: `w` = `[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]`, shape `[2, 2]`;
  alpha row `[ 2+0i 3+0i]`, beta row `[ 1+0i 1+0i]`, `alpha / beta` =
  `[ 2+0i 3+0i]`; matches the plain `eig` spectrum.
- generalized `TRI2` / `B2`: `w` = `[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]`; alpha
  `[ 2+0i 3+0i]`, beta `[ 1+0i 2+0i]`, `alpha / beta` = `[ 2+0i 1.5+0i]`.
- generalized `diag(2,6)` / `diag(4,2)`: `w` =
  `[[ 2+0i 6+0i]\n [ 4+0i 2+0i]]`; alpha `[ 2+0i 6+0i]`, beta
  `[ 4+0i 2+0i]`, `alpha / beta` = `[ 0.5+0i 3+0i]`.
- homogeneous stack layouts (asserted displays; see §6):
  - RowMajor standard `[2,3,3]` → `w [2, 2, 3]` with display
    `[[[ 2+0i 3+0i 4+0i]\n  [ 1+0i 1+0i 1+0i]]\n\n [[ 5+0i 6+0i 7+0i]\n  [ 1+0i 1+0i 1+0i]]]`,
    right `[2, 3, 3]`;
  - ColMajor standard `[3,3,2]` → `w [2, 3, 2]` with display
    `[[[ 2+0i 5+0i]\n  [ 3+0i 6+0i]\n  [ 4+0i 7+0i]]\n\n [[ 1+0i 1+0i]\n  [ 1+0i 1+0i]\n  [ 1+0i 1+0i]]]`,
    right `[3, 3, 2]`;
  - RowMajor generalized stack `[2,2,2]` with single `b` → `w [2, 2, 2]` with
    display `[[[ 2+0i 3+0i]\n  [ 1+0i 2+0i]]\n\n [[ 4+0i 6+0i]\n  [ 1+0i 2+0i]]]`,
    right `[2, 2, 2]`.
  This confirms the doc statement that the pair keeps the input rank and sits
  in the matrix-axis position: batch-pair-N under RowMajor, pair-N-batch under
  ColMajor.
- singular `B = diag(1, 0)` with `A = diag(2, 6)`: plain → `[ 2+0i inf+0i]`;
  homogeneous → `[[ 2+0i 6+0i]\n [ 1+0i 0+0i]]`.
- zero `A` with `B = diag(1, 0)`: plain → `[ 0+0i NaN+0i]`; homogeneous →
  `[[ 0+0i 0+0i]\n [ 1+0i 0+0i]]`.
- complex NaN forms (both `eig` and `eigvals`; displays use `NaN+NaNi`, no
  space):
  - `diag(1+i, 0)` / `diag(1, 0)`: plain `[ 1+1i NaN+NaNi]`; homogeneous
    `[[ 1+1i 0+0i]\n [ 1+0i 0+0i]]`;
  - `diag(0, 1+i)` / `0`: plain `[ NaN+NaNi inf+0i]`; homogeneous
    `[[ 0+0i 1+1i]\n [ 0+0i 0+0i]]`;
  - `diag(0, 1+i)` / `diag(1, 0)`: plain `[ 0+0i inf+0i]`; homogeneous
    `[[ 0+0i 1+1i]\n [ 1+0i 0+0i]]`.
  The first two cover the docs' "`nan+nan j` otherwise" branch (a slice contains
  a non-real alpha); the real zero-`A` case covers the "`nan+0j` when every
  alpha is real" branch. Note `inf` over a zero beta is `inf+0i`, not
  `inf+inf i`.
- all side spellings (`EigSide::{None,Left,Right,Both}`, the four strings,
  `FlagSide::L/R`) work in the standard, generalized, and homogeneous forms;
  presence flags are asserted (see `doc_eig_side_forms_openblas`,
  `doc_eig_generalized_openblas`, `doc_eig_homogeneous_openblas`,
  `doc_eig_generalized_homogeneous_openblas`).

**Static dimensions, zero sizes**

- Faer `Ix2` input → `w: Tensor<_, DeviceFaer, Ix1>`, `right:
  Tensor<_, DeviceFaer, Ix2>`; OpenBLAS `Ix2` → `w Ix1`, `right Ix2`.
- 0×0: `w` shape `[0]`, `right` shape `[0, 0]`, on both devices.
- RowMajor empty batch `[0, 2, 2]`: `w [0, 2]`, `right [0, 2, 2]`.
- ColMajor empty batch `[2, 2, 0]`: `w [2, 0]`, `right [2, 2, 0]`.
  (No elements to inspect; only shapes are assertable.)

**Tuple/side types (asserted displays)**

- `EigSide` default: `Right`; `wants` table:
  `None (false,false)`, `Left (true,false)`, `Right (false,true)`,
  `Both (true,true)`.
- parsing: `"none" -> None`, `"left" -> Left`, `"right" -> Right`,
  `"both" -> Both` via both `TryFrom<&str>` and `FromStr`;
  `"up"` and `"Right"` → `InvalidValue` body `invalid eig side 'up'` /
  `invalid eig side 'Right'`.
- `FlagSide::L -> Left`, `FlagSide::R -> Right`.
- `Homogeneous` debug `Homogeneous`; `Homogeneous::default() == Homogeneous`.
- `(W, VL, VR)` shapes: `[2] [2, 2] [2, 2]`; `(W, T)` from right-only and
  left-only; `(W, T, T)` from both; rebuilt-from-tuple has both fields.
- conversion panic messages (all asserted exactly; also see §3):
  - `(W, T)` both present: `EigResult: both eigenvector sides are present; convert to (W, T, T) instead`
  - `(W, T)` neither present: ``EigResult: no eigenvector side is present; read `eigenvalues` directly``
  - `(W, T, T)` left only: `EigResult: only the left eigenvectors are present; convert to (W, T) instead`
  - `(W, T, T)` right only: `EigResult: only the right eigenvectors are present; convert to (W, T) instead`
  - `(W, T, T)` neither: ``EigResult: no eigenvector side is present; read `eigenvalues` directly``

### 1.3 Ownership, aliasing and scratch facts

- **Outputs are always fresh**: the ownership tests assert that returned
  tensors do not alias their inputs (fresh pointers for the spectrum and/or
  present blocks, depending on the form, on OpenBLAS; read-only/view/owned on
  Faer), and the generalized helper checks that `left` and `right` are
  pointer-distinct when both are present. The two eigenvector fields are
  `Option`; a present block never aliases the input.
- **Read-only inputs are untouched**: `&a` and `a.view()` stay equal to their
  saved copies on both devices; the transposed view and read-only `b` were
  checked on OpenBLAS (the only device with generalized forms), as were
  read-only generalized inputs (§6: `doc_eig_standard_faer` for Faer;
  `doc_eig_ownership_openblas` and `doc_eig_generalized_openblas` for
  OpenBLAS).
- **Faer**: read-only and owned inputs are only read; `eig(a.to_owned())` consumes
  the tensor and returns fresh buffers. No mutable impl (compile-time E0277).
- **OpenBLAS read-only / view / transposed view**: copied into the device-order
  work layout; input untouched.
- **OpenBLAS in-order mutable**: used as `GEEV`/`GGEV` scratch and **is
  overwritten in place** for the general matrices tested. The draft tests assert
  only that the input **changed** (`mutable in-order input changed: true`), not
  its post-call bytes, because the post-call contents are unspecified (the
  probe observed the LAPACK Schur form; see the probe-only note below).
- **OpenBLAS off-order mutable**: copied into a work buffer and **not written
  back**; the caller's tensor stays intact. Asserted for `eig` (F-order GEN2
  under a RowMajor device) and generalized `eig` (`b` F-order), and for
  `eigvals`.
- **Owned tensors**: consumed as scratch; result buffers are fresh (pointer
  checks). A Faer owned input is consumed but not observed to change.
- **Generalized ownership matrix**: all 16 combinations of `(&a|view|owned|mut,
  &b|view|owned|mut)` were exercised on `TRI2`/`B2`, each checked for display,
  residual and unit columns. Mutable pairs are overwritten for a general pair;
  the raw probe residues (not contract) are:

  ```text
  a after: [[ -0.36697644225195053 0.40431443155855185]
            [ 0 5.449941112642005]]
  b after: [[ 1.7292716941540136 0.8197542494057096]
            [ 0 1.1565562581988778]]
  ```

  For the already-triangular `TRI2`/`B2` pair and for homogeneous mutable forms,
  the probe observed the inputs left as they were; that is because they are
  already in (generalized) Schur form, **not** a contract. Do not document a
  post-call value; the docs correctly say "treat every non-read-only input as
  destroyed."
- Probe-only raw in-order `eig` residue for `GEN2` on OpenBLAS (do not paste;
  unspecified):
  `[[ -0.3722813232690143 -1]\n [ 0 5.372281323269014]]`.
- Homogeneous owned and mutable forms were exercised for the generalized
  `TRI2`/`B2` pair (`a.to_owned(), b.to_owned(), Homogeneous` and both
  `view_mut()`); the standard homogeneous tests are read-only. Results only;
  no post-call bytes are asserted.
- No result field aliases another result field (`left` vs `right` pointer
  distinct when both present); residual blocks are independent of the inputs.

### 1.4 Eigenvector normalization and invariants

- The draft tests never pin eigenvector entries for a general matrix. They
  assert:
  - standard right residual `A V == V diag(w)` (shape-checked allclose);
  - standard left residual `U^H A == diag(w) U^H`;
  - generalized right `A V == B V diag(w)` and left
    `U^H A == diag(w) U^H B`;
  - every column of a 2-D eigenvector block has unit Euclidean norm within
    `1e-12` (explicit absolute check).
  All residual checks pass at `rt::allclose(..., Some(1e-12))` (rtol 1e-12,
  default atol 1e-8) on every exercised case, including complex standard and
  complex generalized both sides.
- The blocks are **not orthonormal** for a non-normal matrix; only the diagonal
  of `V^H V` is asserted (unit columns). Do not write "orthogonal eigenvectors"
  for `eig`.
- Only diagonal inputs pin eigenvector displays: `diag(2,5)` →
  `[[1+0i,0+0i],[0+0i,1+0i]]`; generalized `diag(2,6)`/`diag(4,2)` → identity.
- Device differences for the same input (probe, not pinned):
  - `GEN2` right block, OpenBLAS:
    `[[ -0.8245648401323938+0i -0.4159735579192842+0i]\n [ 0.5657674649689923+0i -0.9093767091321241+0i]]`;
    Faer differs in the last digit (`-0.41597355791928425`, `0.5657674649689922`).
  - c64 triangular right block: OpenBLAS `0.9128709291752769+0i` vs Faer
    `0.912870929175277+0i`; other entries likewise differ in the last digit.
  - ROT right block is identical on both devices in the probe, including a
    `+-0i` element: `[[ 0.7071067811865475+0i 0.7071067811865475+-0i]\n [ 0-0.7071067811865475i 0+0.7071067811865475i]]`.
    Avoid pasting eigenvector displays for rotation/general matrices; use the
    diagonal identity or only the spectrum.
- **"Largest component is real" caution**: `eig.md` / `blas_impl/eig.rs` say a
  standard complex eigenvector's largest component is real. For `ROT` the two
  components tie in modulus (0.7071 each): the probe output has one real
  `0.7071+0i` and one pure-imaginary `∓0.7071i` component of equal modulus.
  For c64 standard right/left, the probe's max-modulus entries are real
  (`1+0i`, `0.9128709291752769+0i`), and Faer's c64 probe also has a real max
  entry. The draft tests do **not** assert this property. If kept in prose,
  qualify it as LAPACK's normalization of a chosen largest component (and
  restrict it to CPU-BLAS standard eigenvectors); do not claim it for Faer,
  generalized, or tied-modulus matrices. The safer documentation already in
  the file is "eigenvectors are not unique; compare the spectrum, residuals and
  column norms".
- For generalized eigenvectors, unit norm on both sides is asserted for the
  real pair `TRI2`/`B2` and (right and left) for the complex pair; the doc's
  "rescaled on both sides" is supported for the tested cases.

### 1.5 Failure conditions

All runtime errors below were produced with the fallible `eig_f` / `eigvals_f`
and asserted by variant + exact body. `eig` itself panics through the error
anchor; the probe panic payload was:

```text
RSTSR Error (backtrace disabled): InvalidLayout("rstsr-linalg-traits/src/ref_impl_blas.rs:407: Error::InvalidLayout : eig: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3")
```

(and the Faer equivalent from `faer_impl/eig.rs:74`). The panic text carries a
source line, so the tests use `_f` for error-message evidence and do not pin
that payload.

**Faer**

| Trigger | Variant | Exact asserted body |
| --- | --- | --- |
| non-square `eig` | `InvalidLayout` | `eig: the matrix must be square, got 2x3 : m = 2 not equal to n = 3` |
| non-square `eigvals` | `InvalidLayout` | `eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3` |
| 1-D / 0-D `eig` or `eigvals` | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= 2` / `... got 0 : ndim >= 2` |

**OpenBLAS**

| Trigger | Variant | Exact asserted body |
| --- | --- | --- |
| non-square `eig` | `InvalidLayout` | `eig: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3` |
| non-square `eigvals` | `InvalidLayout` | `eigvals: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3` |
| 1-D / 0-D `eig` or `eigvals` | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` / `... got 0 : ndim >= inner_ndim` |
| invalid side `"up"` (standard, homogeneous, generalized, generalized homogeneous) | `InvalidValue` | `invalid eig side 'up'` |
| invalid side `"Right"` (case-sensitive) | `InvalidValue` | `invalid eig side 'Right'` |
| generalized `a` 2×2 vs `b` 3×3 | `InvalidLayout` | `eig: a and b must share the matrix shape, got [2, 2] vs [3, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]` |
| generalized `a` 2×2 vs `b` 2×3 | `InvalidLayout` | `eig: a and b must share the matrix shape, got [2, 2] vs [2, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [2, 3]` |
| generalized `b` 1-D | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| broadcast `a` batch 2 vs `b` batch 3 | `InvalidLayout` | `Broadcasting failed. : d1 = 3 not equal to d2 = 2` |
| static-rank `a Ix2`, `b Ix3` (plain and homogeneous) | `InvalidLayout` | ``eig: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() \|\| ndim_a >= ndim_b`` |
| `EigSide::try_from("up")`, `"up".parse::<EigSide>()` | `InvalidValue` | `invalid eig side 'up'` |

`eigvals` uses the same bodies with `eigvals` in place of `eig` where noted;
`eigvals` shape-mismatch / broadcast / static-rank bodies are asserted in
`doc_eigvals_refusals_openblas` (both plain and homogeneous broadcast, plain
and homogeneous static rank).

**Full error `Display` examples (probe; source line numbers can shift):**
`rstsr-linalg-traits/src/ref_impl_blas.rs:407: Error::InvalidLayout : eig:
matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] =
3`; `rstsr-common/src/layout/broadcast.rs:70: Error::InvalidLayout :
Broadcasting failed. : d1 = 3 not equal to d2 = 2`;
`rstsr-linalg-traits/src/traits_def.rs:313` (standard side) and `:349`
(generalized/homogeneous side): `Error::InvalidValue : invalid eig side 'up'`;
`faer_impl/eig.rs:74` / `faer_impl/eigvals.rs:35` / `faer_impl/batch.rs:40`
for the Faer errors. The tests intentionally strip the
`<path>:<line>: Error::<Variant> : ` prefix so the assertions survive line
shifts; the body includes the `rstsr_assert!` detail (` : inner_a[...]`).

**Other panics / refusals**

- `EigResult` tuple conversions panic with the exact messages listed in §1.2;
  tested for both-present, neither-present, left-only, right-only, and on a
  Faer right-only result for `(W, T, T)`.
- Faer side/generalized/`Homogeneous`/mutable forms and `eigvals` side forms are
  compile-time errors, not runtime panics (§5). Likewise `eig(&ba, side)` is a
  two-argument call error E0061 (the API is tuple-based).
- A mixed-device generalized pair (`Faer` `a` + `OpenBLAS` `b`) is a compile
  error E0277 (probed). The runtime `DeviceMismatch` branch in
  `ref_impl_blas.rs:417` is therefore not reachable in the single-`DeviceBLAS`
  facade; docs may keep the panic bullet, but it is defensive/not exercised.
- **Not exercised**: Faer eigen-decomposition failure (`FaerError` mapping);
  CPU-BLAS driver info/non-convergence failure (all tested errors are
  pre-driver layout/argument errors); CUDA/HIP `UnImplemented` and poison/NaN
  behavior; empty-input CUDA refusals.

### 1.6 Surprises / writing cautions for `eig`

1. **Dtype is always complex**, even for real spectra: `[ 2+0i 3+0i]`, not
   `[ 2 3]`. `c64` input also yields `Complex<f64>`. Show the `+0i` display in
   examples.
2. **Order is backend order, unsorted**: diagonal `diag(3,1,2)` stays
   `[ 3+0i 1+0i 2+0i]`; generalized `TRI2`/`B2` prints `[ 2+0i 1.5+0i]`.
   Don't show sorted output as a rule; no Faer-vs-OpenBLAS order difference was
   observed. `eigvals` and `eig` agreed exactly on every input where the draft
   tests wrote a parity assertion (standard, rotation, general, complex,
   generalized, homogeneous, f32, RowMajor/ColMajor stacks, static).
3. **Faer is standard/right-only**: `eig(a)` only, `left` always `None`, no
   mutable input. Side forms on Faer are compile errors, not `UnImplemented`
   (unlike CUDA/HIP, which refuse at run time).
4. **OpenBLAS normalizes standard eigenvectors to unit norm and generalized
   eigenvectors on both sides**; Faer rescales to unit norm too, but its last
   digits differ from OpenBLAS. Never compare eigenvector entries across
   devices; only diagonal matrices have pinned displays here.
5. **Tied-modulus / `+-0i` displays**: rotation eigenvectors show a `+-0i`
   element and a tie between a real and an imaginary component of largest
   modulus. The "largest component is real" phrase is LAPACK orientation, not a
   clean invariant; see §1.4.
6. **Scratch semantics**: in-order mutable/owned may be overwritten; off-order
   mutable is **not** written back; nothing is written back to an owned input
   and no output aliases an input. The post-call scratch bytes are unspecified
   (probe-only values above); don't show them.
7. **`Homogeneous` keeps the input rank**: pair axes replace the eigenvalue
   axis, so a 2-D input gives a 2-D `[2, N]` spectrum and a stack keeps its rank
   (`[2, 2, 3]` RowMajor, `[2, 3, 2]` ColMajor). `alpha` is row 0/batch-pair 0,
   `beta` row 1/pair 1; standard `beta` is ones. Non-homogeneous divides
   `alpha / beta`; singular `B` produces `inf` or `NaN` (display `NaN+0i` for
   real slices, `NaN+NaNi` for complex slices; zero beta with non-real alpha is
   still `inf+0i`).
8. **`EigResult` conversions**: `(W, T)` is the convenient one-sided form; it
   panics on `Both` or `None`; `(W, T, T)` panics unless both sides are present.
   Do not write a 3-tuple `let (w, vl, vr): (_, _, _) = result.into();` in docs:
   type inference fails (E0282); use explicit types (as in
   `doc_eig_result_conversions_openblas`) or field access. `(W, T)` with
   `(_, _)` infers fine.
9. **Runtime error bodies differ between Faer and CPU BLAS**: "the matrix must
   be square" vs "matrix a must be square"; `ndim >= 2` vs
   `ndim >= inner_ndim`; test both in docs only if needed. Error `Display`
   includes source file:line; don't paste it as stable API output.
10. **Static-dim overloads type by `a`**: `a Ix2` + `b Ix3` is rejected;
    `a Ix3` + `b Ix2` works and returns an `Ix2` spectrum (and eigenvector
    blocks broadcast to `[2, 2, 2]` in the tested case). Dynamic dims are
    required for a larger `b` batch.
11. **Zero sizes are valid**: 0×0 and empty batches return empty tensors, not
    errors; shapes follow the order rules. CUDA/HIP source additionally refuses
    generalized/left forms even for empty inputs.
12. **`EigResult` has no derives** (source): don't print it with `{:?}`; print
    its fields.

## 2. `eigvals`

### 2.1 Forms exercised and source facts

- **Tests (17)**, in `eigvals.rs`:
  `doc_eigvals_standard_faer`, `doc_eigvals_standard_openblas`,
  `doc_eigvals_complex_faer`, `doc_eigvals_complex_openblas`,
  `doc_eigvals_complex_nan_openblas`, `doc_eigvals_f32_both`,
  `doc_eigvals_stack_orders_faer`, `doc_eigvals_stack_orders_openblas`,
  `doc_eigvals_generalized_openblas`,
  `doc_eigvals_generalized_ownership_openblas`,
  `doc_eigvals_homogeneous_openblas`,
  `doc_eigvals_homogeneous_stacks_openblas`,
  `doc_eigvals_ownership_openblas`, `doc_eigvals_static_dims_both`,
  `doc_eigvals_zero_size_both`, `doc_eigvals_refusals_faer`,
  `doc_eigvals_refusals_openblas`.
- **Call forms exercised**: `eigvals(a)` on both devices (read-only, view,
  owned, mutable on OpenBLAS); `eigvals((a, Homogeneous))`;
  `eigvals((a, b))`; `eigvals((a, b, Homogeneous))`; `eigvals_f` for valid and
  refused calls. No side slot; equality with `eig((a, EigSide::None)).eigenvalues`
  asserted for `TRI2` on both devices.
- **Shapes/dtypes**: same matrix/stack/static/zero-size set as `eig`; `f64`,
  `f32`, `Complex<f64>`; RowMajor/ColMajor; generalized broadcasts and ColMajor
  generalized stack; static `Ix1`/`Ix2` outputs; 0×0 and empty batches.
- **Implementations inspected**: Faer `faer_impl/eigvals.rs` (bare standard
  only; `faer_impl/batch.rs` dims check); CPU BLAS `blas_impl/eigvals.rs` +
  `ref_impl_blas.rs`; generated per-device `linalg_auto_impl/eigvals.rs`; CUDA
  `func_impl/eigvals.rs` calls the same `ref_impl_eig_nd_f` with
  `EigSide::None` and `homogeneous`.
- **Faer limits**: `eigvals((a, Homogeneous))`, `eigvals((a, b))`, and mutable
  inputs are compile errors (§5). CUDA/HIP generalize refusal at runtime is
  source-only; `eigvals` always runs the two-eigenvalue-flag-off path.

### 2.2 Exact outputs asserted

The full stdout is in §6; all of these are **asserted**:

- **Standard**:
  - `TRI2` → `[ 2+0i 3+0i]`, shape `[2]`, dtype `num_complex::Complex<f64>`;
    identical to `eig(&TRI2).eigenvalues` and `eig((&TRI2, EigSide::None))`.
  - `ROT2` → `[ 0+1i 0-1i]`; `GEN2` →
    `[ -0.3722813232690143+0i 5.372281323269014+0i]`; `DIAG312` →
    `[ 3+0i 1+0i 2+0i]`; all on both devices.
  - f32 `diag(2,5)` → `[ 2+0i 5+0i]`; dtype `num_complex::Complex<f32>`.
- **Complex**: `C` → `[ 1+1i 2-1i]` (Faer and OpenBLAS); complex generalized
  `C`/`diag(1,2)` → `[ 1+1i 1-0.5i]` (OpenBLAS).
- **Stacks**: exact same RowMajor/ColMajor displays and shapes as `eig`
  (`[2, 3]` and `[3, 2]`), both devices.
- **Generalized**: `TRI2`/`B2` → `[ 2+0i 1.5+0i]`; `diag(2,6)`/`diag(4,2)` →
  `[ 0.5+0i 3+0i]`; broadcasts (`a` stack / `b` single and vice versa) and
  ColMajor generalized stack exactly as in §1.2; all match
  `eig(...).eigenvalues`, and the fallible `eigvals_f` form is asserted to
  agree.
- **Homogeneous**:
  - standard `TRI2`: `[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]`, `[2, 2]`; alpha
    `[ 2+0i 3+0i]`, beta `[ 1+0i 1+0i]`, lambda `[ 2+0i 3+0i]`;
  - generalized diagonal pair: `[[ 2+0i 6+0i]\n [ 4+0i 2+0i]]`, alpha
    `[ 2+0i 6+0i]`, beta `[ 4+0i 2+0i]`, lambda `[ 0.5+0i 3+0i]`;
  - generalized `TRI2`/`B2`: `[[ 2+0i 3+0i]\n [ 1+0i 2+0i]]`, alpha
    `[ 2+0i 3+0i]`, beta `[ 1+0i 2+0i]`, lambda `[ 2+0i 1.5+0i]`;
  - stack layouts: RowMajor standard `[2, 2, 3]`, ColMajor standard
    `[2, 3, 2]`, RowMajor generalized `[2, 2, 2]`, with the same displays as in
    §1.2; `alpha`/`beta` slices are checked explicitly;
  - singular/zero NaN forms and complex `NaN+NaNi` forms exactly as §1.2, plus
    both plain and homogeneous spectra.
- **Ownership**: read-only `GEN2`, view, transposed view, off-order mutable stay
  intact; in-order mutable changes (`mutable in-order input changed: true`),
  and the output is fresh; owned fresh; generalized 16 combos; homogeneous
  read-only/view/owned/mutable agree.
- **Static/zero**: static `Ix2` → `Ix1`, generalized `Ix2`+`Ix2` → `Ix1`,
  static stack `Ix3`+`Ix2` → `Ix2` `[[ 2+0i 1.5+0i]\n [ 4+0i 3+0i]]`; 0×0
  `[0]`, empty batch `[0,2]` / `[2,0]`.
- **Errors**: Faer and OpenBLAS bodies exactly as §1.5 with `eigvals` in the
  message; generalized shape mismatch (`[2,2] vs [3,3]` and `[2,2] vs [2,3]`),
  `b` 1-D, broadcast (plain and homogeneous), static rank (plain and
  homogeneous), 1-D/0-D.

### 2.3 Ownership and aliasing

Same facts as `eig` (§1.3), directly asserted for `eigvals`: read-only, view,
transposed view, in-order mutable (changed only; post-call bytes unspecified),
off-order mutable (unchanged), owned (fresh output), generalized 16 combinations
(of which in-order mutable pair both changed, off-order mutable `b` unchanged),
homogeneous ownership variants, and pointer checks that the spectrum never
aliases an input. The exact probe-only in-order residue is the same Schur
scratch residue shown in §1.3; do not document it.

### 2.4 Failure conditions

See the tables in §1.5. `eigvals`-specific asserted strings:

- Faer: `eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3`;
  `linalg: expected at least 2 dimensions, got 1/0 : ndim >= 2`.
- OpenBLAS: `eigvals: matrix a must be square, got 2x3 : inner_a[0] = 2 not
  equal to inner_a[1] = 3`;
  `eigvals: a and b must share the matrix shape, got [2, 2] vs [3, 3] :
  inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]`;
  `eigvals: a and b must share the matrix shape, got [2, 2] vs [2, 3] : ...`;
  `Broadcasting failed. : d1 = 3 not equal to d2 = 2` (plain and homogeneous
  generalized);
  ``eigvals: the static-dim overloads type the result by `a`, so `b` cannot
  have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims :
  static_ndim_a.is_none() || ndim_a >= ndim_b`` (plain and homogeneous).
- `eigvals` has no side slot: `eigvals((&ba, EigSide::Right|Left))`,
  `eigvals((&ba, "right"))`, `eigvals((&ba, FlagSide::L))` are E0277 compile
  errors; mutable inputs on Faer and generalized/`Homogeneous` forms on Faer are
  also compile errors (§5).
- Not exercised: driver info/convergence errors, Faer failure, CUDA/HIP runtime
  refusals.

### 2.5 Surprises / writing cautions for `eigvals`

1. **`eigvals` and `eig` rounding parity**: on every input where a parity
   assertion was written, the two produced identical `Display` strings and
   `allclose(..., 0.0)` was true (`TRI2`, `ROT2`, `GEN2`, f32, RowMajor/ColMajor
   stacks, generalized, complex, homogeneous, static). The docs' "may differ at
   the level of rounding" is still the safe contract (different driver
   flags/code path); the draft tests pin equality only for these inputs, so if a
   future backend changes rounding these tests will fail and reveal that the
   doc's "may differ" should remain.
   Do not promise exact equality in docs; do not claim a difference either (none
   observed).
2. **No side argument**; `eigvals(a)` is always the `EigSide::None` path, and it
   agrees with `eig((a, EigSide::None)).eigenvalues` (asserted for `TRI2`).
3. **Shapes are exactly `eig`'s `eigenvalues` shapes**: standard `[...,N]` /
   `[N,...]`, generalized broadcast batch, homogeneous pair-in-matrix-position
   keeping rank; zero sizes and static-dim typing follow the same rules.
4. **`Homogeneous` output is not the quotient**: for generalized problems the
   alpha row is **not** the non-homogeneous spectrum (`alpha` of
   `TRI2`/`B2` is `[ 2, 3]`, while `eigvals` returns `[ 2, 1.5]`); compute
   `alpha / beta`. This is the easiest mistake to make in a doc example.
5. **NaN/inf**: same rules as `eig`, including `NaN+NaNi` for complex slices
   and `inf+0i` (not `inf+inf i`).
6. **Faer limitation**: `eigvals(a)` only; `eigvals((a, Homogeneous))` and
   `eigvals((a, b))` are compile errors, not runtime `UnImplemented`.
7. **Output ownership**: spectrum is fresh; in-order mutable inputs may be
   overwritten; off-order mutable inputs are not written back; no result aliases
   an input.
8. **No sorting**: same evidence as `eig` (`diag(3,1,2)` on both devices).

## 3. `EigResult`, `EigSide`, `Homogeneous` support

### 3.1 `EigResult<W, VL, VR>`

- Field order `(eigenvalues, left, right)` confirmed by `(W, VL, VR)` conversion
  and round-trip; the `(W, T)` conversion picked the left block from a left-only
  result and the right block from a right-only result, and matched their exact
  block displays (the two blocks differ for `TRI2`, so the mapping is not
  ambiguous).
- `(W, T, T)` returns `(w, left, right)` in that order; asserted against a
  same-run `Both` result.
- All five panic paths produce the exact messages in §1.2; tested on OpenBLAS
  results plus a Faer right-only result for `(W, T, T)`.
- The Faer right-only result converts via `(W, T)` without panic.
- `EigResult` has no derives (source): `Debug`/`Clone` are not available; fields
  are public.
- `left` is `None` on Faer always; on OpenBLAS it is `Some` exactly for
  `Left`/`Both`; `right` exactly for `Right`/`Both`; bare form is `Right`. Same
  for homogeneous and generalized forms.

### 3.2 `EigSide`

- `#[non_exhaustive]`; default `Right`; `wants_left()` / `wants_right()` table
  asserted for all four variants.
- Both `TryFrom<&str>` and `FromStr` accept `"none"`, `"left"`, `"right"`,
  `"both"` and return `InvalidValue` with body `invalid eig side '<input>'` for
  other strings (`"up"`, `"Right"` tested).
- `From<FlagSide>` maps `L -> Left`, `R -> Right`.
- In `eig`, the string/flag forms delegate to the enum forms; flags and strings
  are accepted in standard, homogeneous, generalized, and generalized
  homogeneous positions (asserted).
- Docs' statement that `eigvals` has no side slot is enforced at compile time
  (§5).
- Availability: Faer bare only; CUDA/HIP source refuses `Left`/`Both` with
  `UnImplemented` (not run).

### 3.3 `Homogeneous`

- Unit struct, passed by value as the second positional element after `a` (or
  after `(a, b, side)` in generalized forms); it occupies the side slot when no
  side is given (`eig((a, Homogeneous))` = default `Right` side, asserted).
- Pair semantics and layout: see §1.2/§2.2; `alpha` is pair row 0, `beta` row 1;
  standard `beta` is ones; generalized `lambda = alpha / beta`; stack layouts
  keep the input rank.
- Implemented on OpenBLAS (tested) and source-implemented on CUDA/HIP (refused
  with `UnImplemented` for generalized); no Faer form (compile error, §5).
- `Debug` prints `Homogeneous`; `Default` equals itself; `PartialEq` works.

## 4. Rustdoc-ready candidate examples

These six blocks were compiled and run in a temporary `probe_candidates` test
module (all six passed; outputs verified); they are not part of the final draft
modules. Hidden `#` lines supply imports/device setup and assertions. Every
`//` line is real captured output.

**C1 — Faer standard problem; one-sided `(W, T)` conversion**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let (w, v): (_, _) = rt::linalg::eig(&a).into();
println!("{w}");
// [ 2+0i 3+0i]
println!("{:?}", v.shape());
// [2, 2]
# assert_eq!(format!("{w}"), "[ 2+0i 3+0i]");
# assert_eq!(format!("{:?}", v.shape()), "[2, 2]");
```

**C2 — Faer diagonal input; canonical right eigenvectors**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceFaer::default();
# device.set_default_order(RowMajor);
let d = rt::asarray((vec![2.0_f64, 0.0, 0.0, 5.0], [2, 2].c(), &device));
let (w, v): (_, _) = rt::linalg::eig(&d).into();
println!("{w}\n{v}");
// [ 2+0i 5+0i]
// [[ 1+0i 0+0i]
//  [ 0+0i 1+0i]]
# assert_eq!(format!("{w}\n{v}"), "[ 2+0i 5+0i]\n[[ 1+0i 0+0i]\n [ 0+0i 1+0i]]");
```

**C3 — OpenBLAS both-sided request; presence and shapes**

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::EigSide;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::eig((&a, EigSide::Both));
println!("{}", result.eigenvalues);
// [ 2+0i 3+0i]
println!("{:?} {:?} {:?}", result.eigenvalues.shape(), result.left.as_ref().unwrap().shape(), result.right.as_ref().unwrap().shape());
// [2] [2, 2] [2, 2]
# assert!(result.left.is_some() && result.right.is_some());
# let bare = rt::linalg::eig(&a);
# assert!(bare.left.is_none() && bare.right.is_some());
# let none = rt::linalg::eig((&a, "none"));
# assert!(none.left.is_none() && none.right.is_none());
```

**C4 — OpenBLAS `Homogeneous`; `alpha`, `beta`, and their quotient**

```rust
# use rstsr::prelude::*;
# use rstsr::prelude::linalg::Homogeneous;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let result = rt::linalg::eig((&a, Homogeneous));
println!("{}", result.eigenvalues);
// [[ 2+0i 3+0i]
//  [ 1+0i 1+0i]]
let alpha = result.eigenvalues.i((0, ..)).to_owned();
let beta = result.eigenvalues.i((1, ..)).to_owned();
println!("{}", &alpha / &beta);
// [ 2+0i 3+0i]
# assert_eq!(format!("{}", result.eigenvalues), "[[ 2+0i 3+0i]\n [ 1+0i 1+0i]]");
# assert_eq!(format!("{}", &alpha / &beta), "[ 2+0i 3+0i]");
```

**C5 — OpenBLAS generalized problem; one-sided `(W, T)` conversion**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(RowMajor);
let a = rt::asarray((vec![2.0_f64, 1.0, 0.0, 3.0], [2, 2].c(), &device));
let b = rt::asarray((vec![1.0_f64, 0.0, 0.0, 2.0], [2, 2].c(), &device));
let (w, v): (_, _) = rt::linalg::eig((&a, &b)).into();
println!("{w}");
// [ 2+0i 1.5+0i]
println!("{:?}", v.shape());
// [2, 2]
# assert_eq!(format!("{w}"), "[ 2+0i 1.5+0i]");
# assert_eq!(format!("{:?}", v.shape()), "[2, 2]");
```

**C6 — ColMajor stack order (`eigvals`; shared order notice for `eig`)**

```rust
# use rstsr::prelude::*;
# let mut device = DeviceOpenBLAS::default();
# device.set_default_order(ColMajor);
let data = vec![2.0_f64, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, 4.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0];
let a = rt::asarray((data, [3, 3, 2].f(), &device));
let w = rt::linalg::eigvals(&a);
println!("{w}");
// [[ 2+0i 5+0i]
//  [ 3+0i 6+0i]
//  [ 4+0i 7+0i]]
println!("{:?}", w.shape());
// [3, 2]
# assert_eq!(format!("{w}"), "[[ 2+0i 5+0i]\n [ 3+0i 6+0i]\n [ 4+0i 7+0i]]");
# assert_eq!(format!("{:?}", w.shape()), "[3, 2]");
```

For the `eig` version of C6, the same data/device gives `eigenvalues.shape() ==
[3, 2]` and `right.shape() == [3, 3, 2]`; that is asserted in
`doc_eig_stack_orders_openblas` (it was not part of the temporary C6 run). For
C3's `eig` doc, avoid unannotated 3-tuple destructuring (see §1.6 item 8); use
field access or explicit types.

## 5. Compile-time refusals (non-compiling forms)

A temporary probe file exercising the 26 forms summarized below was compiled
with the same command; the build failed as expected with 26 errors (22 × E0277,
4 × E0061). The log is not retained in the repository, but representative compiler
text is quoted below. In addition, the mixed-device pair `eig((&fa, &ba))` was
probed separately and failed with E0277.

| Expression | Error | Diagnostic (key text) |
| --- | --- | --- |
| `eig((&fa, EigSide::Right))` (also `Left`, `Both`, `None`) | E0277 | `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): EigAPI<_>` not satisfied; help lists only `DeviceOpenBLAS` impls + "and 148 others" |
| `eig((&fa, "right"))`, `eig((&fa, FlagSide::L))`, `eig((&fa, Homogeneous))`, `eig((&fa, EigSide::Right, Homogeneous))` | E0277 | same Faer tuple bound |
| `eig((&fa, &fb))`, `eig((&fa, &fb, EigSide::Right))` | E0277 | same; generalized help shows BLAS tuple impls |
| `eig(fam.view_mut())`, `eig_f(fam.view_mut())` | E0277 | `TensorBase<Storage<DataMut<'_, Vec<f64>>, f64, _>, _>: EigAPI<_>` not satisfied |
| `eig(&fa, EigSide::Right)` | E0061 | this function takes 1 argument but 2 were supplied |
| `eigvals((&fa, Homogeneous))`, `eigvals((&fa, &fb))` | E0277 | `(&TensorBase<..., DeviceFaer>, _): EigvalsAPI<_>` not satisfied |
| `eigvals(fam.view_mut())`, `eigvals_f(fam.view_mut())` | E0277 | `TensorBase<Storage<DataMut<'_, Vec<f64>>, ...>, _>: EigvalsAPI<_>` not satisfied |
| `eigvals((&ba, EigSide::Right))`, `eigvals((&ba, EigSide::Left))`, `eigvals((&ba, "right"))`, `eigvals((&ba, FlagSide::L))` | E0277 | `(&TensorBase<..., DeviceOpenBLAS>, _): EigvalsAPI<_>` not satisfied; help lists only `(..., Homogeneous)` + generalized/mutable impls |
| `eig(&ba, EigSide::Right)`, `eig(&ba, "right")`, `eig(&ba, Homogeneous)` | E0061 | this function takes 1 argument but 2 were supplied |
| `eig((&ba, Some(EigSide::Right)))` | E0277 | `(&TensorBase<..., DeviceOpenBLAS>, _>, Option<_>): EigAPI<_>` not satisfied |
| `eig((&ba, &bb, EigSide::Right, 0))` | E0277 | `(&TensorBase<..., DeviceOpenBLAS>, _>, _, _, {integer}): EigAPI<_>` not satisfied |
| mixed devices `eig((&fa, &ba))` | E0277 | Faer tuple not an `EigAPI`; only `DeviceOpenBLAS` tuple impls listed |

Representative excerpts (from the temporary probe; line numbers in
`tmp_l2a.rs` are irrelevant and omitted):

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, _): EigAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2a.rs:23:29
    |
 23 |     let _ = rt::linalg::eig((&fa, EigSide::Right));
    |             --------------- ^^^^^^^^^^^^^^^^^^^^^ the trait `EigAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, _>, _)`
    |
    = help: the following other types implement trait `EigAPI<Inp>`:
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, &str)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, EigSide)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, Homogeneous)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, FlagSide)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, &TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              ...
            and 148 others
```

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, _): EigvalsAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2a.rs:44:33
    |
 44 |     let _ = rt::linalg::eigvals((&ba, EigSide::Right));
    |             ------------------- ^^^^^^^^^^^^^^^^^^^^^ the trait `EigvalsAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceOpenBLAS>, _>, _)`
    |
    = help: the following other types implement trait `EigvalsAPI<Inp>`:
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, Homogeneous)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, &TensorBase<_, DB>)
              ...
            and 28 others
```

```text
error[E0061]: this function takes 1 argument but 2 arguments were supplied
   --> rstsr-linalg-traits/tests/tmp_l2a.rs:35:13
    |
 35 |     let _ = rt::linalg::eig(&fa, EigSide::Right);
    |             ^^^^^^^^^^^^^^^      -------------- unexpected argument #2 of type `EigSide`
    |
help: remove the extra argument
    |
 35 -     let _ = rt::linalg::eig(&fa, EigSide::Right);
 35 +     let _ = rt::linalg::eig(&fa);
```

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, _>, Option<_>): EigAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2a.rs:53:29
    |
 53 |     let _ = rt::linalg::eig((&ba, Some(EigSide::Right)));
    |             --------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `EigAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>, Option<_>)`
```

Accepted tuple-impl lists exposed by those help messages (source/compiler
evidence): for `eig`: `(&Tensor, &str)`, `(&Tensor, EigSide)`,
`(&Tensor, Homogeneous)`, `(&Tensor, FlagSide)`, generalized `(&Tensor,
&Tensor)` / `(&Tensor, Tensor)` and mutable variants; for `eigvals`:
`(&Tensor, Homogeneous)`, generalized tuples and mutable variants; plus the bare
and single-tensor forms. There is no `Option<side>` or arbitrary extra-argument
overload, and no numeric flags parameter.

Furthermore, a tuple-destructuring type-inference issue (not an API refusal) was
found while preparing C3: `let (w, vl, vr): (_, _, _) = result.into();` fails
with E0282 (`type annotations needed`); specifying all three element types (as
in `doc_eig_result_conversions_openblas`) or accessing fields works. `(w, v):
(_, _)` infers fine (C1/C2/C5).

## 6. Verbatim captured stdout (all 38 tests)

This is the complete `--nocapture` stdout of the final run (build lines
removed): the first line is `running 38 tests`; the test-runner order is
alphabetical. Every printed line is asserted in the test that prints it. The
final `test result` line confirms 38 passed, 0 failed.

```text
running 38 tests
test eig::doc_eig::doc_eig_complex_faer ... real rotation eigenvalues:
[ 0+1i 0-1i]
complex eigenvalues:
[ 1+1i 2-1i]
complex-input eigenvalue dtype: num_complex::Complex<f64>
ok
test eig::doc_eig::doc_eig_complex_nan_openblas ... complex singular-B eigenvalues (diag(1+i, 0) / diag(1, 0)):
[ 1+1i NaN+NaNi]
homogeneous:
[[ 1+1i 0+0i]
 [ 1+0i 0+0i]]
zero-B eigenvalues (diag(0, 1+i) / 0):
[ NaN+NaNi inf+0i]
homogeneous:
[[ 0+0i 1+1i]
 [ 0+0i 0+0i]]
complex singular-B eigenvalues (diag(0, 1+i) / diag(1, 0)):
[ 0+0i inf+0i]
homogeneous:
[[ 0+0i 1+1i]
 [ 1+0i 0+0i]]
ok
test eig::doc_eig::doc_eig_complex_openblas ... complex standard eigenvalues:
[ 1+1i 2-1i]
complex standard: left=true right=true
complex generalized eigenvalues:
[ 1+1i 1-0.5i]
complex generalized: left=true right=true
ok
test eig::doc_eig::doc_eig_diagonal_faer ... eigenvalues:
[ 2+0i 5+0i]
eigenvectors:
[[ 1+0i 0+0i]
 [ 0+0i 1+0i]]
eigenvalues shape: [2], eigenvectors shape: [2, 2]
unsorted diagonal eigenvalues:
[ 3+0i 1+0i 2+0i]
ok
test eig::doc_eig::doc_eig_f32_both ... faer f32 eigenvalues:
[ 2+0i 5+0i]
openblas f32 eigenvalues:
[ 2+0i 5+0i]
f32 eigenvalue dtype: num_complex::Complex<f32>
ok
test eig::doc_eig::doc_eig_generalized_homogeneous_openblas ... generalized homogeneous spectrum (diagonal pair):
[[ 2+0i 6+0i]
 [ 4+0i 2+0i]]
alpha:
[ 2+0i 6+0i]
beta:
[ 4+0i 2+0i]
lambda = alpha / beta:
[ 0.5+0i 3+0i]
generalized homogeneous spectrum:
[[ 2+0i 3+0i]
 [ 1+0i 2+0i]]
alpha:
[ 2+0i 3+0i]
beta:
[ 1+0i 2+0i]
lambda = alpha / beta:
[ 2+0i 1.5+0i]
generalized homogeneous None: left=false right=false
generalized homogeneous Left: left=true right=false
generalized homogeneous Right: left=false right=true
generalized homogeneous Both: left=true right=true
generalized homogeneous str 'none': left=false right=false
generalized homogeneous str 'left': left=true right=false
generalized homogeneous str 'right': left=false right=true
generalized homogeneous str 'both': left=true right=true
generalized homogeneous flag L: left=true right=false
generalized homogeneous flag R: left=false right=true
(a, b, Homogeneous): left=false right=true
singular-B eigenvalues:
[ 2+0i inf+0i]
singular-B homogeneous spectrum:
[[ 2+0i 6+0i]
 [ 1+0i 0+0i]]
zero-A singular-B eigenvalues:
[ 0+0i NaN+0i]
zero-A singular-B homogeneous spectrum:
[[ 0+0i 0+0i]
 [ 1+0i 0+0i]]
ok
test eig::doc_eig::doc_eig_generalized_openblas ... generalized eigenvalues:
[ 2+0i 1.5+0i]
(a, b): left=false right=true
diagonal generalized eigenvalues:
[ 0.5+0i 3+0i]
diagonal generalized right eigenvectors:
[[ 1+0i 0+0i]
 [ 0+0i 1+0i]]
(a, b, Both): left=true right=true
left shape: [2, 2], right shape: [2, 2]
generalized None: left=false right=false
generalized Left: left=true right=false
generalized Right: left=false right=true
generalized Both: left=true right=true
generalized str 'none': left=false right=false
generalized str 'left': left=true right=false
generalized str 'right': left=false right=true
generalized str 'both': left=true right=true
generalized flag L: left=true right=false
generalized flag R: left=false right=true
generalized stack eigenvalues (a stack, b single):
[[ 2+0i 1.5+0i]
 [ 4+0i 3+0i]]
generalized stack: eigenvalues [2, 2], right [2, 2, 2]
generalized stack eigenvalues (a single, b stack):
[[ 2+0i 1.5+0i]
 [ 1+0i 0.75+0i]]
generalized stack: eigenvalues [2, 2], right [2, 2, 2]
generalized column-major stack eigenvalues:
[[ 2+0i 4+0i]
 [ 1.5+0i 3+0i]]
generalized column-major stack: eigenvalues [2, 2], right [2, 2, 2]
ok
test eig::doc_eig::doc_eig_generalized_ownership_openblas ... generalized mutable eigenvalues:
[ -0.2122144504490262+0i 4.712214450449024+0i]
generalized mutable inputs overwritten: a=true b=true
off-order mutable b after:
[[ 2 0]
 [ 0 1]]
ok
test eig::doc_eig::doc_eig_homogeneous_openblas ... (a, Homogeneous): left=false right=true
homogeneous spectrum:
[[ 2+0i 3+0i]
 [ 1+0i 1+0i]]
homogeneous spectrum shape: [2, 2]
alpha row:
[ 2+0i 3+0i]
beta row:
[ 1+0i 1+0i]
lambda = alpha / beta:
[ 2+0i 3+0i]
homogeneous None: left=false right=false
homogeneous Left: left=true right=false
homogeneous Right: left=false right=true
homogeneous Both: left=true right=true
homogeneous str 'none': left=false right=false
homogeneous str 'left': left=true right=false
homogeneous str 'right': left=false right=true
homogeneous str 'both': left=true right=true
homogeneous flag L: left=true right=false
homogeneous flag R: left=false right=true
ok
test eig::doc_eig::doc_eig_homogeneous_stacks_openblas ... row-major homogeneous spectrum:
[[[ 2+0i 3+0i 4+0i]
  [ 1+0i 1+0i 1+0i]]

 [[ 5+0i 6+0i 7+0i]
  [ 1+0i 1+0i 1+0i]]]
row-major homogeneous: eigenvalues [2, 2, 3], right [2, 3, 3]
column-major homogeneous spectrum:
[[[ 2+0i 5+0i]
  [ 3+0i 6+0i]
  [ 4+0i 7+0i]]

 [[ 1+0i 1+0i]
  [ 1+0i 1+0i]
  [ 1+0i 1+0i]]]
column-major homogeneous: eigenvalues [2, 3, 2], right [3, 3, 2]
generalized row-major homogeneous spectrum:
[[[ 2+0i 3+0i]
  [ 1+0i 2+0i]]

 [[ 4+0i 6+0i]
  [ 1+0i 2+0i]]]
generalized row-major homogeneous: eigenvalues [2, 2, 2], right [2, 2, 2]
ok
test eig::doc_eig::doc_eig_ownership_openblas ... read-only eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
read-only input after:
[[ 1 2]
 [ 3 4]]
transposed-view eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
mutable in-order eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
mutable in-order input changed: true
off-order mutable input before:
[[ 1 3]
 [ 2 4]]
off-order mutable eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
off-order mutable input after:
[[ 1 3]
 [ 2 4]]
mutable Both: left=true right=true
ok
test eig::doc_eig::doc_eig_refusals_faer ... eig: the matrix must be square, got 2x3 : m = 2 not equal to n = 3
eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= 2
linalg: expected at least 2 dimensions, got 0 : ndim >= 2
linalg: expected at least 2 dimensions, got 1 : ndim >= 2
linalg: expected at least 2 dimensions, got 0 : ndim >= 2
ok
test eig::doc_eig::doc_eig_refusals_openblas ... eig: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
invalid eig side 'up'
invalid eig side 'Right'
invalid eig side 'up'
invalid eig side 'up'
invalid eig side 'up'
eig: a and b must share the matrix shape, got [2, 2] vs [3, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]
eig: a and b must share the matrix shape, got [2, 2] vs [2, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [2, 3]
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
Broadcasting failed. : d1 = 3 not equal to d2 = 2
eig: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b
eig: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b
ok
test eig::doc_eig::doc_eig_result_conversions_openblas ... (W, VL, VR) eigenvalues:
[ 2+0i 3+0i]
(W, VL, VR) shapes: [2] [2, 2] [2, 2]
(W, T) from right-only eigenvalues:
[ 2+0i 3+0i]
(W, T) from left-only eigenvalues:
[ 2+0i 3+0i]
(W, T) from left-only block shape: [2, 2]
(W, T, T) eigenvalues:
[ 2+0i 3+0i]
rebuilt from (W, VL, VR): left=true right=true
(W, T) from both sides panics: EigResult: both eigenvector sides are present; convert to (W, T, T) instead
(W, T) from no side panics: EigResult: no eigenvector side is present; read `eigenvalues` directly
(W, T, T) from left-only panics: EigResult: only the left eigenvectors are present; convert to (W, T) instead
(W, T, T) from right-only panics: EigResult: only the right eigenvectors are present; convert to (W, T) instead
(W, T, T) from no side panics: EigResult: no eigenvector side is present; read `eigenvalues` directly
faer (W, T) eigenvalues:
[ 2+0i 3+0i]
(W, T, T) from faer right-only panics: EigResult: only the right eigenvectors are present; convert to (W, T) instead
ok
test eig::doc_eig::doc_eig_side_forms_openblas ... bare: left=false right=true
None: left=false right=false
Left: left=true right=false
Right: left=false right=true
Both: left=true right=true
str 'none': left=false right=false
str 'left': left=true right=false
str 'right': left=false right=true
str 'both': left=true right=true
flag L: left=true right=false
flag R: left=false right=true
ok
test eig::doc_eig::doc_eig_side_type ... default side: Right (is Right: true)
None: wants_left=false wants_right=false
Left: wants_left=true wants_right=false
Right: wants_left=false wants_right=true
Both: wants_left=true wants_right=true
parse 'none': None / None
parse 'left': Left / Left
parse 'right': Right / Right
parse 'both': Both / Both
invalid eig side 'up'
invalid eig side 'up'
flag L -> Left
flag R -> Right
Homogeneous debug: Homogeneous, default equals: true
ok
test eig::doc_eig::doc_eig_stack_orders_faer ... row-major slot 0 matrix:
[[ 2 1 0]
 [ 0 3 1]
 [ 0 0 4]]
row-major eigenvalues:
[[ 2+0i 3+0i 4+0i]
 [ 5+0i 6+0i 7+0i]]
row-major eigenvalues shape: [2, 3]
row-major eigenvectors shape: [2, 3, 3]
row-major slot 0 eigenvalues:
[ 2+0i 3+0i 4+0i]
row-major slot 1 eigenvalues:
[ 5+0i 6+0i 7+0i]
column-major slot 0 matrix:
[[ 2 1 0]
 [ 0 3 1]
 [ 0 0 4]]
column-major eigenvalues:
[[ 2+0i 5+0i]
 [ 3+0i 6+0i]
 [ 4+0i 7+0i]]
column-major eigenvalues shape: [3, 2]
column-major eigenvectors shape: [3, 3, 2]
column-major batch 0 eigenvalues:
[ 2+0i 3+0i 4+0i]
column-major batch 1 eigenvalues:
[ 5+0i 6+0i 7+0i]
ok
test eig::doc_eig::doc_eig_stack_orders_openblas ... row-major eigenvalues:
[[ 2+0i 3+0i 4+0i]
 [ 5+0i 6+0i 7+0i]]
row-major eigenvalues shape: [2, 3], eigenvectors shape: [2, 3, 3]
column-major eigenvalues:
[[ 2+0i 5+0i]
 [ 3+0i 6+0i]
 [ 4+0i 7+0i]]
column-major eigenvalues shape: [3, 2], eigenvectors shape: [3, 3, 2]
ok
test eig::doc_eig::doc_eig_standard_faer ... eigenvalues:
[ 2+0i 3+0i]
eigenvalues shape: [2]
eigenvalue dtype: num_complex::Complex<f64>
left present: false, right present: true
eigenvectors shape: [2, 2]
ok
test eig::doc_eig::doc_eig_static_dims_both ... faer static eigenvalues:
[ 2+0i 3+0i]
openblas static eigenvalues:
[ 2+0i 3+0i]
openblas static generalized eigenvalues:
[ 2+0i 1.5+0i]
static generalized Both: left=true right=true
openblas static stack generalized eigenvalues:
[[ 2+0i 1.5+0i]
 [ 4+0i 3+0i]]
ok
test eig::doc_eig::doc_eig_zero_size_both ... faer 0x0: eigenvalues [0], right [0, 0]
openblas 0x0: eigenvalues [0], right [0, 0]
faer empty batch [0, 2, 2]: eigenvalues [0, 2], right [0, 2, 2]
openblas empty batch [0, 2, 2]: eigenvalues [0, 2], right [0, 2, 2]
faer empty batch [2, 2, 0]: eigenvalues [2, 0], right [2, 2, 0]
openblas empty batch [2, 2, 0]: eigenvalues [2, 0], right [2, 2, 0]
ok
test eigvals::doc_eigvals::doc_eigvals_complex_faer ... real rotation eigenvalues:
[ 0+1i 0-1i]
complex eigenvalues:
[ 1+1i 2-1i]
ok
test eigvals::doc_eigvals::doc_eigvals_complex_nan_openblas ... complex singular-B eigenvalues (diag(1+i, 0) / diag(1, 0)):
[ 1+1i NaN+NaNi]
homogeneous:
[[ 1+1i 0+0i]
 [ 1+0i 0+0i]]
zero-B eigenvalues (diag(0, 1+i) / 0):
[ NaN+NaNi inf+0i]
homogeneous:
[[ 0+0i 1+1i]
 [ 0+0i 0+0i]]
complex singular-B eigenvalues (diag(0, 1+i) / diag(1, 0)):
[ 0+0i inf+0i]
homogeneous:
[[ 0+0i 1+1i]
 [ 1+0i 0+0i]]
ok
test eigvals::doc_eigvals::doc_eigvals_complex_openblas ... complex eigenvalues:
[ 1+1i 2-1i]
complex generalized eigenvalues:
[ 1+1i 1-0.5i]
ok
test eigvals::doc_eigvals::doc_eigvals_f32_both ... faer f32 eigenvalues:
[ 2+0i 5+0i]
openblas f32 eigenvalues:
[ 2+0i 5+0i]
f32 eigenvalue dtype: num_complex::Complex<f32>
ok
test eigvals::doc_eigvals::doc_eigvals_generalized_openblas ... generalized eigenvalues:
[ 2+0i 1.5+0i]
generalized eigenvalues shape: [2]
diagonal generalized eigenvalues:
[ 0.5+0i 3+0i]
generalized stack (a stack, b single):
[[ 2+0i 1.5+0i]
 [ 4+0i 3+0i]]
generalized stack eigenvalues shape: [2, 2]
generalized stack (a single, b stack):
[[ 2+0i 1.5+0i]
 [ 1+0i 0.75+0i]]
generalized column-major stack:
[[ 2+0i 4+0i]
 [ 1.5+0i 3+0i]]
generalized column-major stack shape: [2, 2]
ok
test eigvals::doc_eigvals::doc_eigvals_generalized_ownership_openblas ... generalized mutable eigenvalues:
[ -0.2122144504490262+0i 4.712214450449024+0i]
generalized mutable inputs overwritten: a=true b=true
off-order mutable b after:
[[ 2 0]
 [ 0 1]]
ok
test eigvals::doc_eigvals::doc_eigvals_homogeneous_openblas ... homogeneous eigenvalues:
[[ 2+0i 3+0i]
 [ 1+0i 1+0i]]
homogeneous eigenvalues shape: [2, 2]
alpha:
[ 2+0i 3+0i]
beta:
[ 1+0i 1+0i]
lambda = alpha / beta:
[ 2+0i 3+0i]
generalized homogeneous eigenvalues (diagonal pair):
[[ 2+0i 6+0i]
 [ 4+0i 2+0i]]
alpha:
[ 2+0i 6+0i]
beta:
[ 4+0i 2+0i]
lambda = alpha / beta:
[ 0.5+0i 3+0i]
generalized homogeneous eigenvalues:
[[ 2+0i 3+0i]
 [ 1+0i 2+0i]]
alpha:
[ 2+0i 3+0i]
beta:
[ 1+0i 2+0i]
lambda = alpha / beta:
[ 2+0i 1.5+0i]
singular-B eigenvalues:
[ 2+0i inf+0i]
singular-B homogeneous eigenvalues:
[[ 2+0i 6+0i]
 [ 1+0i 0+0i]]
zero-A singular-B eigenvalues:
[ 0+0i NaN+0i]
zero-A singular-B homogeneous eigenvalues:
[[ 0+0i 0+0i]
 [ 1+0i 0+0i]]
homogeneous view/owned/mut agree: true
generalized homogeneous owned/mut agree: true
ok
test eigvals::doc_eigvals::doc_eigvals_homogeneous_stacks_openblas ... row-major homogeneous eigenvalues:
[[[ 2+0i 3+0i 4+0i]
  [ 1+0i 1+0i 1+0i]]

 [[ 5+0i 6+0i 7+0i]
  [ 1+0i 1+0i 1+0i]]]
row-major homogeneous eigenvalues shape: [2, 2, 3]
column-major homogeneous eigenvalues:
[[[ 2+0i 5+0i]
  [ 3+0i 6+0i]
  [ 4+0i 7+0i]]

 [[ 1+0i 1+0i]
  [ 1+0i 1+0i]
  [ 1+0i 1+0i]]]
column-major homogeneous eigenvalues shape: [2, 3, 2]
generalized row-major homogeneous eigenvalues:
[[[ 2+0i 3+0i]
  [ 1+0i 2+0i]]

 [[ 4+0i 6+0i]
  [ 1+0i 2+0i]]]
generalized row-major homogeneous eigenvalues shape: [2, 2, 2]
ok
test eigvals::doc_eigvals::doc_eigvals_ownership_openblas ... read-only eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
read-only input after:
[[ 1 2]
 [ 3 4]]
transposed-view eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
mutable in-order eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
mutable in-order input changed: true
off-order mutable input before:
[[ 1 3]
 [ 2 4]]
off-order mutable eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
off-order mutable input after:
[[ 1 3]
 [ 2 4]]
ok
test eigvals::doc_eigvals::doc_eigvals_refusals_faer ... eigvals: the matrix must be square, got 2x3 : m = 2 not equal to n = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= 2
linalg: expected at least 2 dimensions, got 0 : ndim >= 2
ok
test eigvals::doc_eigvals::doc_eigvals_refusals_openblas ... eigvals: matrix a must be square, got 2x3 : inner_a[0] = 2 not equal to inner_a[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
eigvals: a and b must share the matrix shape, got [2, 2] vs [3, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [3, 3]
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
Broadcasting failed. : d1 = 3 not equal to d2 = 2
Broadcasting failed. : d1 = 3 not equal to d2 = 2
eigvals: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b
eigvals: the static-dim overloads type the result by `a`, so `b` cannot have more batch axes than `a` (a is 2-D, b is 3-D); use dynamic dims : static_ndim_a.is_none() || ndim_a >= ndim_b
eigvals: a and b must share the matrix shape, got [2, 2] vs [2, 3] : inner_a = [2, 2] not equal to inner_b.as_slice() = [2, 3]
ok
test eigvals::doc_eigvals::doc_eigvals_stack_orders_faer ... row-major eigenvalues:
[[ 2+0i 3+0i 4+0i]
 [ 5+0i 6+0i 7+0i]]
row-major eigenvalues shape: [2, 3]
column-major eigenvalues:
[[ 2+0i 5+0i]
 [ 3+0i 6+0i]
 [ 4+0i 7+0i]]
column-major eigenvalues shape: [3, 2]
ok
test eigvals::doc_eigvals::doc_eigvals_stack_orders_openblas ... row-major eigenvalues:
[[ 2+0i 3+0i 4+0i]
 [ 5+0i 6+0i 7+0i]]
row-major eigenvalues shape: [2, 3]
column-major eigenvalues:
[[ 2+0i 5+0i]
 [ 3+0i 6+0i]
 [ 4+0i 7+0i]]
column-major eigenvalues shape: [3, 2]
ok
test eigvals::doc_eigvals::doc_eigvals_standard_faer ... eigenvalues:
[ 2+0i 3+0i]
eigenvalues shape: [2]
eigenvalue dtype: num_complex::Complex<f64>
eigvals == eig eigenvalues: true
real rotation eigenvalues:
[ 0+1i 0-1i]
general eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
eigvals == eig eigenvalues (general): true
unsorted diagonal eigenvalues:
[ 3+0i 1+0i 2+0i]
ok
test eigvals::doc_eigvals::doc_eigvals_standard_openblas ... eigenvalues:
[ 2+0i 3+0i]
eigenvalues shape: [2]
eigenvalue dtype: num_complex::Complex<f64>
eigvals == eig eigenvalues: true
real rotation eigenvalues:
[ 0+1i 0-1i]
general eigenvalues:
[ -0.3722813232690143+0i 5.372281323269014+0i]
eigvals == eig eigenvalues (general): true
unsorted diagonal eigenvalues:
[ 3+0i 1+0i 2+0i]
ok
test eigvals::doc_eigvals::doc_eigvals_static_dims_both ... faer static eigenvalues:
[ 2+0i 3+0i]
openblas static eigenvalues:
[ 2+0i 3+0i]
openblas static generalized eigenvalues:
[ 2+0i 1.5+0i]
openblas static stack generalized eigenvalues:
[[ 2+0i 1.5+0i]
 [ 4+0i 3+0i]]
ok
test eigvals::doc_eigvals::doc_eigvals_zero_size_both ... faer 0x0: eigenvalues [0]
openblas 0x0: eigenvalues [0]
faer empty batch [0, 2, 2]: eigenvalues [0, 2]
openblas empty batch [0, 2, 2]: eigenvalues [0, 2]
faer empty batch [2, 2, 0]: eigenvalues [2, 0]
openblas empty batch [2, 2, 0]: eigenvalues [2, 0]
ok

test result: ok. 38 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s

```

## 7. Not exercised / open items

- **CUDA/HIP runtime behavior**: not runnable here. Source inspected:
  `crates-device/rstsr-cuda/src/linalg/func_impl/{eig,eigvals}.rs` and
  `ref_impl_blas.rs::ref_impl_eig_nd_f`; `crates-device/rstsr-hip/src/linalg`
  is a symlink to the CUDA `linalg` tree. Source confirms the
  generalized/left/both `UnImplemented` refusal with entry-specific messages,
  the standard `Right`/`None` and `Homogeneous` paths, and that the refusal
  precedes conversion (empty inputs included). Device `GEEV`/`GGEV` values,
  stream poison/NaN-fill behavior, and `linalg_check_info` were not run.
- **Other CPU BLAS devices** (`DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`,
  `DeviceKML`, `DeviceAccelerate`): only OpenBLAS was run; they share the
  generated `linalg_auto_impl`/`blas_impl` code and `DeviceBLAS` alias pattern.
  The docs' "six CPU BLAS devices implement every form" is source-backed, but
  runtime evidence here is OpenBLAS-only.
- **Faer failure paths**: `FaerError` from a non-converging/failing eigen
  decomposition was not triggered; only layout/dims errors were tested.
- **Driver info/convergence failures** on CPU BLAS were not triggered; all
  runtime errors exercised are pre-driver layout/argument errors. The
  illegal-argument error from the driver and the convergence-failure error are
  source-only.
- **CUDA/HIP left/both refusal messages** were not printed at runtime; the
  `DeviceMismatch` branch at `ref_impl_blas.rs:417` was not reachable in this
  single-`DeviceBLAS` facade (mixed devices fail at compile time).
- **Dtypes**: `f64`, `f32`, `Complex<f64>` tested; `Complex<f32>` and integer
  inputs were not. Source bounds require floating/complex data; docs' "real
  dtype's complex counterpart" is evidenced for `f32` and `f64`.
- **`f32` invariants**: residuals were checked at `1e-5` for faer and OpenBLAS;
  unit-column checks were not run for `f32` (they are complex-`f64` specific in
  the draft tests).
- **Complex generalized left residual** was checked for the triangular pair
  `C`/`diag(1,2)` in `doc_eig_complex_openblas`; real generalized left/right and
  complex standard left/right were checked. A complex residual with non-triangular
  matrices was not separately exercised.
- **Repeated eigenvalues / defective matrices**: not in the final draft tests
  (probe-only `JORDAN = [[2,1],[0,2]]` gave `[ 2+0i 2+0i]` and tiny eigenvector
  differences between devices). The docs' "basis chosen inside a repeated
  eigenspace is a backend choice" is not pinned by final tests.
- **NumPy/SciPy/Array API**: not run; doc `# Notes of API accordance` claims
  are not tested here.
- **Overflow/underflow-safe division** for `alpha / beta` was not stress-tested;
  only singular/zero beta (`inf`, `NaN+0i`, `NaN+NaNi`) and exact pairs were
  exercised.
- **Transposed views on Faer** and **strided subviews** were not specifically
  exercised (transposed read-only view tested on OpenBLAS; `b` off-order tested).
- **Faer `eig` on `GEN2`** is probe-only (display agrees with OpenBLAS); final
  Faer `eig` tests use `TRI2`, `DIAG2`, `DIAG312`, `ROT2`, `C`, f32, stacks, and
  static/zero-size cases. The docs can use `TRI2`/`DIAG2` displays which are
  asserted on both paths.

## 8. Files, cleanup and verification

- Created (only files written under `rstsr/` by this worker):
  - `rstsr/rstsr-linalg-traits/tests/doc_draft/eig.rs` — 21 tests, 1706 lines;
  - `rstsr/rstsr-linalg-traits/tests/doc_draft/eigvals.rs` — 17 tests, 898 lines.
- Temporary wiring `rstsr/rstsr-linalg-traits/tests/tmp_l2a.rs` contained exactly:

  ```rust
  #![cfg(feature = "faer")]
  #[path = "doc_draft/eig.rs"]
  mod eig;
  #[path = "doc_draft/eigvals.rs"]
  mod eigvals;
  ```

  and was **deleted** after the final run (it is gitignored by `tmp*`, so it did
  not appear in `git status`). No probe module remains in either test file.
- Verification command (reproducible):
  ```console
  cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 \
    cargo test -p rstsr-linalg-traits --test tmp_l2a --release --features faer \
    -- --test-threads=1 --nocapture
  ```
  Observed: `38 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`; two
  consecutive runs had identical test stdout; `rustfmt --check --edition 2021`
  passes on both files; no compiler warnings from the test modules.
- `git status --short` after deleting `tmp_l2a.rs` (HEAD `0ae9b915`, branch
  `261217/docs-revamp`; output taken at cleanup time):

  ```text
   M rstsr-linalg-traits/src/traits_def.rs
  ?? rstsr-linalg-traits/src/docs/eig.md
  ?? rstsr-linalg-traits/src/docs/eigvals.md
  ?? rstsr-linalg-traits/src/docs/lstsq.md
  ?? rstsr-linalg-traits/src/docs/matrix_rank.md
  ?? rstsr-linalg-traits/src/docs/pinv.md
  ?? rstsr-linalg-traits/src/docs/schur.md
  ?? rstsr-linalg-traits/src/docs/svd.md
  ?? rstsr-linalg-traits/src/docs/svdvals.md
  ?? rstsr-linalg-traits/tests/doc_draft/eig.rs
  ?? rstsr-linalg-traits/tests/doc_draft/eigvals.rs
  ?? rstsr-linalg-traits/tests/doc_draft/lstsq.rs
  ?? rstsr-linalg-traits/tests/doc_draft/matrix_rank.rs
  ?? rstsr-linalg-traits/tests/doc_draft/pinv.rs
  ?? rstsr-linalg-traits/tests/doc_draft/schur.rs
  ?? rstsr-linalg-traits/tests/doc_draft/svd.rs
  ?? rstsr-linalg-traits/tests/doc_draft/svdvals.rs
  ```

  From this worker: only `rstsr-linalg-traits/tests/doc_draft/eig.rs` and
  `rstsr-linalg-traits/tests/doc_draft/eigvals.rs` are new. The other entries
  (`M rstsr-linalg-traits/src/traits_def.rs`, untracked `src/docs/*.md` and
  sibling `doc_draft/{lstsq,matrix_rank,pinv,schur,svd,svdvals}.rs`) belong to
  other workers and were not touched; other workers may have added entries after
  this snapshot. No git write command was run; no `src/`, `Cargo.toml`, or
  sibling `doc_draft` file was edited.
- Repository paths in this report are for the writer's verification only;
  authored docstrings must state behavior inline without repository-local links
  or paths (core policy §7, linalg profile §9).

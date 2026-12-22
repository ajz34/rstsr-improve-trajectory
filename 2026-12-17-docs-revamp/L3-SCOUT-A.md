# L3-SCOUT-A — Fact pack: `expm`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm`

Read-only evidence gathered for the L3 matrix-functions documentation batch. Scope:
the seven dispatch families `expm`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`,
`tanhm`. No repository files were edited; no builds/tests were run; no temporary
probes were left behind. The only file written is this report.

## 0. Repo state, pins, method, conventions

- Repo: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, **HEAD `9b967262`**
  (checked before and during scouting).
- **Every `path:line` citation in this report is pinned to HEAD `9b967262`**
  (read with `git show HEAD:<path>`). The working tree was being edited
  concurrently by sibling agents, so worktree line numbers drift:
  - as observed, modified: `rstsr-linalg-traits/src/{faer_impl/mod.rs (+6), lib.rs (+13), prelude.rs (+8), prelude_dev.rs (+8), ref_impl_blas.rs (+8)}`,
    `rstsr/src/docs/{array_api_standard_extension.md (+1), cheatsheet_linalg.md (+3)}`,
    `rstsr/tests/cheatsheet/parity.py (+6)`, `rstsr/tests/cheatsheet_linalg.rs (+14)`;
  - untracked in-flight drafts: `rstsr-linalg-traits/tests/doc_draft/*.rs`
    (all seven families plus `sqrtm`/`logm`/`funm`/`fractional_matrix_power`);
    these are not evidence and not cited;
  - **current worktree `ref_impl_blas.rs` line N = HEAD line N+8**; `lib.rs`,
    `prelude.rs`, `prelude_dev.rs`, `faer_impl/mod.rs` have their own offsets
    above. `blas_impl/*.rs`, `traits_def.rs`, `stack.rs`, `matfun/*.rs`, device
    crates and all test files were unmodified and are HEAD-accurate.
- Reference pins: SciPy `dcd143708c` (main, 2026-12-17; the repo test fixtures
  themselves name "SciPy 1.18.1", e.g. `SHARED/func_f64/expm.rs:2,155`) at
  `~/Git-Others/scipy`; NumPy `v2.5.2` (`48fecee545`) at `~/Git-Others/numpy`;
  Netlib LAPACK `6ec7f2bc4` at `~/Git-Others/lapack`.
- Method: static source reading across the whole call chain (trait table →
  `blas_impl` → `ref_impl_blas` → `matfun::expm` → driver GESV), cross-checked
  with SciPy's Python and C sources and LAPACK. The only computation performed
  was a Python reimplementation of the `pick_pade_structure` criteria (used to
  check fixtures and one finding below); **it is not a Rust run and no Rust or
  SciPy build was executed**. Where a claim is derived rather than directly read
  from source, it is marked *derived*.
- Abbreviations (paths relative to the repo root unless another checkout):
  - `L1/` = `rstsr-linalg-traits/src/`
  - `BT/` = `rstsr-blas-traits/src/`
  - `SHARED/` = `rstsr-blas-traits/src/blas_tests_impl/linalg_func/`
  - `SCIPY/` = `~/Git-Others/scipy/`; `NUMPY/` = `~/Git-Others/numpy/`;
    `LAPACK/` = `~/Git-Others/lapack/`.
  - Bare SciPy file names in citations resolve as: `_matfuncs.py` =
    `SCIPY/scipy/linalg/_matfuncs.py`; `_basic.py` =
    `SCIPY/scipy/linalg/_basic.py`; `_matfuncs_expm.c` =
    `SCIPY/scipy/linalg/src/batched_linalg/_matfuncs_expm.c`; `_util.py` =
    `SCIPY/scipy/_lib/_util.py`; `_linalg_solve.hpp` =
    `SCIPY/scipy/linalg/src/batched_linalg/_linalg_solve.hpp`.
  - Naming: RSTSR's test alias `c64` is `num::Complex<f64>` (so `func_c64` is
    the complex-double directory; `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_c64/mod.rs:18`),
    and `c32` below means `Complex<f32>`. SciPy's C `scipy_c64`/`scipy_c128`
    mean complex-float/complex-double; when citing SciPy C kernels I name the
    kernel (`matrix_exponential_c` / `matrix_exponential_z`) to avoid the
    clash.

### 0.1 Headline facts for the anchor writer

1. **All seven are one uniform family shape**: one dispatch trait (`ExpmAPI`,
   `SinmAPI`, `CosmAPI`, `TanmAPI`, `SinhmAPI`, `CoshmAPI`, `TanhmAPI`), one
   panic anchor (e.g. `expm`), one fallible twin (e.g. `expm_f`), four input
   forms (`&TensorAny`, `TensorView`, `Tensor`, `TensorMut`), and
   `type Out = Tensor<T, DeviceBLAS, D>` — **dtype never changes and there is no
   result enum / builder / options struct**. Contrast the four Schur-form
   functions (`sqrtm`/`logm`/`funm`/`fractional_matrix_power`), whose public
   `Out` is `MatrixFunctionResult<...>` (e.g. `L1/blas_impl/sqrtm.rs:71`; enum
   `L1/traits_def.rs:1429`). The comment that motivates this contrast is
   `L1/ref_impl_blas.rs:1487-1488` ("the dtype never changes, so the result is a
   plain tensor").
2. **`blas_impl/*.rs` is not compiled by `rstsr-linalg-traits`** (`L1/lib.rs:4-11`
   declares no `blas_impl`) and is not rendered there. The seven files are
   symlinked into the six CPU BLAS device crates as
   `src/linalg_auto_impl/<family>.rs` (e.g.
   `crates-device/rstsr-openblas/src/linalg_auto_impl/expm.rs ->
   ../../../../rstsr-linalg-traits/src/blas_impl/expm.rs`). Authored anchor docs
   must be created as `L1/docs/<family>.md` (none of the seven exist yet at HEAD)
   and attached via the `docs` column of the three `duplicate!` tables in
   `L1/traits_def.rs`; all 21 docs cells for these seven are currently `[]`.
3. **Inputs are never mutated in any form, including owned `Tensor` and
   `TensorMut`.** The conversion helper (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`)
   aliases in-order owned buffers as `Mut`, but these seven functions only take
   `.view()` of the converted buffer (`L1/ref_impl_blas.rs:1519-1527` for
   `expm`, `:1690-1698` for trig/hyper); off-order mutable inputs are copied to
   a new buffer and never written back. The blas_impl module phrase "the input is
   consumed as scratch only as far as the stack conversion goes" is
   **misleading/stale** for these seven: the conversion layer supports in-place
   write-back for other linalg families (e.g. `inv`/`solve_*` call
   `clone_to_mut`, `L1/blas_impl/inv.rs:42`), but these seven contain no
   `clone_to_mut` and no `Drop` write-back (and the Schur-form matrix functions
   likewise only read; see §1.3 and Cross-family summary). Outputs are always
   fresh and zero-initialized (`:1521`, `:1692`).
4. **Shape/order contract**: rank ≥ 2 (matrix axes are the last two under
   `RowMajor`, the first two under `ColMajor`; remaining axes are batch); no
   broadcasting (unary); output shape = input shape; output is contiguous in the
   device default order; 1×1 accepted; empty (`n == 0` or empty batch) returns
   an empty result without any driver call; rank<2 or non-square → `InvalidLayout`
   (**all seven require square**).
5. **Methods**: `expm` is a scaling-and-squaring Padé port of SciPy's
   `_matfuncs_expm.c` (degrees m∈{3,5,7,9,13}, exact 1-norms for A⁸/A¹⁰ at every
   n, 1×1/diagonal shortcuts, triangular refresh, `?GESV` Padé solve).
   `cosm`/`sinm` are the real/imag parts of `expm(iA)` (real input) or half
   sums/differences of `expm(±iA)` (complex input); `tanm = solve(cosm, sinm)`;
   `sinhm`/`coshm` are half `expm(±A)`; `tanhm = solve(coshm, sinhm)`.
6. **Error surface** (see §1.5): `InvalidLayout` for rank<2/non-square;
   `InvalidValue` with a GESV payload (`"Lapack GESV (info = N)"`) for a singular
   Padé denominator (`expm`) or singular `cosm`/`coshm` (`tanm`/`tanhm`). No
   finite-input checks, no rcond/ill-conditioning warning (SciPy's `tanm`/
   `tanhm` can warn `LinAlgWarning`). Singularity is untested everywhere.
7. **Devices**: implemented only by the six CPU BLAS devices (OpenBLAS, MKL,
   BLIS, AOCL, KML, Accelerate) through the shared symlinked source; no
   `DeviceFaer`, `DeviceCpuSerial`, `DeviceCuda`, or `DeviceHip` implementation
   → calling on those is a **compile-time trait-bound error**, not a runtime
   `UnImplemented` error. Calling requires facade features `linalg` + one of the
   six CPU BLAS features (`rstsr/Cargo.toml:39,54,59,97-105`).
8. **Three source-derived numerical findings/traps (not runtime-verified; detail
   in `## expm`)**:
   - the spin estimator's helper computes `|A| x` where SciPy's `dgemv("T", ...)`
     computes `|A|^T x`, so the Rust criteria estimate a max-row-sum ratio while
     SciPy estimates the 1-norm ratio; on non-symmetric matrices this can select
     a different `(m, s)` (one example below);
   - Rust has **no overflow fallback** for non-finite norms/spins: `usize_ceil_log2`
     maps non-finite to `0` (explicitly unit-tested), whereas SciPy retries with
     a rebuilt `s_norm`/`fallback` path; extreme inputs are untested;
   - the triangular refresh forms `(e^{d_{i+1}} - e^{d_i})/(d_{i+1} - d_i)` from
     already-exponentiated diagonals, whereas SciPy anchors the same sinch at the
     larger exponent using `expm1` (to avoid cancellation); untested corner.
9. **`ExpmAPI` is the only one of the 38 dispatch traits missing from the
   user-facing prelude** (`L1/prelude.rs:1-9`): the other six traits are there,
   and all 14 free functions (`expm`/`expm_f` etc.) are at `L1/prelude.rs:13-20`.
   `prelude_dev.rs:3` glob-exports `traits_def::*`, so device crates see it, but
   `rt::linalg::ExpmAPI` is not nameable via `use rstsr::prelude::*`. This is an
   export omission outside the docs-only scope; flag it for a code fix or a
   documented caveat.
10. **Tests**: conformance exists only for f64 and c64 (`SHARED/func_f64/`,
    `SHARED/func_c64/`), with no f32/c32 directories; every one of the 14 files
    has a zero-size test; error cells exist only for f64 `expm`/`cosm` and c64
    `expm`; no test sets `set_default_order(ColMajor)`, tests empty batch,
    singular inputs, NaN/Inf, or f32/c32. The `(m,s)` assertions are blind to the
    orientation issue in item 8.

## Cross-family contract (shared by all seven)

### 1.1 Public surface: traits, anchors, `_f`, prelude, docs wiring

All seven are generated from the three `duplicate!` tables in
`L1/traits_def.rs` (the attachment mechanics are documented at
`L1/traits_def.rs:9-21`). Rows (HEAD line numbers; all three rows per family
currently have an empty `[]` docs column):

| family | trait row | `_f` row | anchor row | trait | anchor | fallible | doc_coverage row |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cosm` | 40 | 95 | 146 | `CosmAPI` | `cosm` | `cosm_f` | `L1/tests/tracking/doc_coverage.csv:26` |
| `coshm` | 41 | 96 | 147 | `CoshmAPI` | `coshm` | `coshm_f` | `:27` |
| `expm` | 47 | 102 | 153 | `ExpmAPI` | `expm` | `expm_f` | `:33` |
| `sinhm` | 64 | 119 | 170 | `SinhmAPI` | `sinhm` | `sinhm_f` | `:50` |
| `sinm` | 65 | 120 | 171 | `SinmAPI` | `sinm` | `sinm_f` | `:51` |
| `tanhm` | 72 | 127 | 178 | `TanhmAPI` | `tanhm` | `tanhm_f` | `:58` |
| `tanm` | 73 | 128 | 179 | `TanmAPI` | `tanm` | `tanm_f` | `:59` |

- Table 1 (trait rows with `type Out`, `func_f`, default `func`) spans
  `L1/traits_def.rs:34-87`; table 2 (`_f` rows, `pub fn <family>_f`) spans
  `:89-138`; table 3 (panic anchors, `pub fn <family>`) spans `:140-189`.
- Default panic behavior: the trait's `func` is `Self::func_f(self).rstsr_unwrap()`
  (`L1/traits_def.rs:79-85`), which panics with `"RSTSR Error: {:?}"` when the
  `backtrace` feature is on and `"RSTSR Error (backtrace disabled): {:?}"`
  otherwise (`rstsr-common/src/error.rs:105-123`).
- Prelude: user-facing exports are `L1/prelude.rs` (`rstsr_traits` lines 1-9,
  `rstsr_funcs` lines 11-22, `rstsr_structs` lines 24-30), re-exported by the facade as
  `rstsr::prelude::linalg` (`rstsr/src/prelude.rs:173-177`) and as
  `rt::linalg` (`rstsr/src/prelude.rs:228-240`, the `pub use super::linalg` at
  `:240` gated by `feature = "linalg"`). All 14 free-function names are present
  at `L1/prelude.rs:13-20`; **`ExpmAPI` is absent from `L1/prelude.rs:1-9`
  while the other six traits are present** (see §0.1 item 9).
- Docs wiring: `L1/lib.rs:4-11` does **not** declare `blas_impl`; the module docs
  there are compiled into the six CPU BLAS device crates under
  `#[cfg(feature = "linalg")] pub mod linalg_auto_impl` (`crates-device/rstsr-openblas/src/lib.rs:15`,
  same line in the other five; `.../linalg_auto_impl/mod.rs` also lists the
  seven modules). Their `use crate::DeviceBLAS;` (e.g.
  `L1/blas_impl/expm.rs:27`) is device-crate-local, confirming they are not
  compiled in `rstsr-linalg-traits`. The seven `docs/<family>.md` anchors do not
  exist yet at HEAD.
- Coverage rows: `L1/tests/tracking/doc_coverage.csv:26,27,33,50,51,58,59` are
  all `family:<name>,family,full,todo,G3c,"anchor <name>; _f <name>_f; trait
  <Name>API"`; all seven are still `todo` at HEAD.
- Caller-facing mentions that already exist: `rstsr/src/docs/array_api_standard_extension.md:80-86`
  (describes `expm` and the trig/hyperbolic functions as RSTSR extensions, CPU
  BLAS only), `rstsr/src/docs/cheatsheet_linalg.md:109-110` (backend note lists
  them), `book/docs/numpy-cheatsheet.mdx:925-931` (rows for all seven, **status
  cells empty**), `book/docs/fundamentals/06-common_functions.mdx:153` (mentions
  matrix functions). None of these are anchors.

### 1.2 Call forms and returned type (Q1)

Each family has the same four `duplicate_item` impl rows, for example
`L1/blas_impl/expm.rs:45-67`:

| input form | conversion | notes |
| --- | --- | --- |
| `&TensorAny<R, T, DeviceBLAS, D>` with `R: DataAPI<Data = Vec<T>>` | `a.view().to_dyn().into()` | borrowed; includes `&Tensor`, `&TensorView` and other `DataAPI` wrappers |
| `TensorView<'a, T, DeviceBLAS, D>` | `a.to_dyn().into()` | by value |
| `Tensor<T, DeviceBLAS, D>` | `a.view_mut().into_dim::<IxD>().into()` | by value (owned) |
| `TensorMut<'a, T, DeviceBLAS, D>` | `a.view_mut().into_dim::<IxD>().into()` | by value, mutable borrow |

- All four return `type Out = Tensor<T, DeviceBLAS, D>` (no `R`, no dtype
  change). `Out` lines: `expm.rs:59`; `sinm.rs:55`; `cosm.rs:55`; `tanm.rs:57`;
  `sinhm.rs:51`; `coshm.rs:51`; `tanhm.rs:54`.
- The trait method names are `expm`/`expm_f`, `sinm`/`sinm_f`, `cosm`/`cosm_f`,
  `tanm`/`tanm_f`, `sinhm`/`sinhm_f`, `coshm`/`coshm_f`, `tanhm`/`tanhm_f`
  (`L1/traits_def.rs:40-41,47,64-65,72-73` and the corresponding table rows).
  The panic anchors are the free functions `rt::linalg::<family>`; the fallible
  ones are `rt::linalg::<family>_f`.
- There are **no keyword arguments, no options/builder structs, no `out=`
  parameter, and no `overwrite_a`/`check_finite` flags**.
- There are no `D`-specific impls (e.g. `Ix2` vs `IxD`) other than the generic
  `D: DimAPI` / `D: DimAPI + ...` rows; the input may be any rank ≥ 2 (see §1.4).

### 1.3 Ownership, stack conversion, write-back (Q2)

The seven all take a `TensorReference` (converted as in §1.2) and call
`overwritable_convert_with_order(a, order)` (`L1/ref_impl_blas.rs:1519` for
`expm`, `:1690` for trig/hyper). Conversion rules in
`rstsr-core/src/tensor/tensor_mutable.rs:227-247`:

- `is_ref` (a `DataReference::Ref`, which is what `&TensorAny`/`TensorView`
  produce; `tensorbase.rs:254-261, 268-293`) → `TensorMutable::Owned(copy)` (`:235-237`);
- owned or mutable in the requested order → `TensorMutable::Mut(alias)` (`:239-240`);
- owned or mutable but off-order → `TensorMutable::ToBeCloned(a, copy)` (`:241-244`).

The call sites then take **only `.view()`** of the converted buffer
(`L1/ref_impl_blas.rs:1524-1527` for `expm`; `:1691-1698` for trig/hyper) and
never write through it. The file defines no `Drop` impl for `TensorMutable`; the
only write-back entry point is `clone_to_mut` (`tensor_mutable.rs:88-96`, used
by its own tests at `:296-299`), and no `clone_to_mut` call appears in the
matfun region (`L1/ref_impl_blas.rs:1455-1800`). Therefore:

- **No input form is ever mutated or written back**, including owned `Tensor`
  and `TensorMut`. A `TensorMut` argument (a `TensorViewMut` alias) is a
  write-through view by type, but these functions never write through it, so the
  caller's data is unchanged; an owned `Tensor` is moved into the call, and the
  kernel still only reads its storage. `expm(a)` and `expm(a.view())` produce
  identical results (tested for f64/c64 `expm` at
  `SHARED/func_f64/expm.rs:334-347` and `SHARED/func_c64/expm.rs:308-327`; those
  tests assert the view-unchanged and view/owned parity cases, but no test passes
  a `TensorMut` or a retained owner of an owned input).
- Every slice is read exactly once; the function produces fresh per-slice outputs
  in column-major buffers (`L1/ref_impl_blas.rs:1475-1484`, `:1645-1650`) and
  assigns them into a fresh output allocated with `zeros_f` (`:1521`, `:1692`).
- Because a clone/copy is used for borrowed and off-order inputs, the consumed
  forms are the natural way to avoid an extra copy, but no scratch is reused
  and no "overwritten" semantics exist. The module docs' phrase "the input is
  consumed as scratch only as far as the stack conversion goes"
  (`L1/blas_impl/expm.rs:18-20`) is **imprecise/misleading** for these seven
  (conversion may alias or copy, but the kernel only reads; nothing is written
  back) and should not be repeated verbatim in the anchors. State instead that
  the input is never modified and outputs are always new.

### 1.4 Shape, matrix axes, batch, empty, output layout (Q3)

All seven use `StackLayout::new(a.layout(), 2, device.default_order())`:
`L1/ref_impl_blas.rs:1496-1497` (`expm`), `:1666-1667` (trig/hyper).

- **Rank < 2**: rejected by `stack_split_layout` with `InvalidLayout` and message
  `"linalg: expected at least 2 dimensions, got {ndim}"`
  (`L1/stack.rs:37-45`, reached from `StackLayout::new` at `:66-69`). The same
  message also exists in `stack_split_shape` (`:21`), but the path used by these
  seven is `stack_split_layout` `:43` via `StackLayout::new` `:66-67`.
- **Matrix axes**: under `RowMajor` device default, the **last two** axes form
  the matrix and the leading axes are batch; under `ColMajor`, the **first two**
  axes form the matrix and the trailing axes are batch (`L1/stack.rs:3-7`,
  `:19-27`; `stack_shape` at `:29-34` returns the same shape for a unary op).
- **No broadcasting**: each input has exactly one data array; there is no
  multi-operand shape/broadcast machinery on this path. Output shape equals input
  shape (`stack_shape`, `L1/stack.rs:29-34`).
- **Batch behavior**: the stack walks each batch slice independently and
  sequentially; no cross-slice state (`L1/stack.rs:93-102, 106-108`; call sites
  `L1/ref_impl_blas.rs:1523-1528`, `:1694-1699`).
- **Square requirement** (all seven): a non-square matrix is `InvalidLayout`:
  - `expm`: message `"expm: matrix a must be square, got {}x{}"`
    (`L1/ref_impl_blas.rs:1499-1506`).
  - trig/hyper: message `"{}: matrix a must be square, got {}x{}"` with the
    family name supplied at the call sites: `cosm` `:1714`, `sinm` `:1729`,
    `tanm` `:1743`, `coshm` `:1758`, `sinhm` `:1774`, `tanhm` `:1791` (check at
    `:1669-1677`).
  - `rstsr_assert_eq!` adds `" : inner[0] = M not equal to inner[1] = N"` and
    prefixes `file:line: Error::InvalidLayout : ` (`rstsr-common/src/error.rs:183-256`).
- **1×1 is allowed** (and `expm` returns `exp(a)` directly, §2.1); 2×2 and larger
  take the general paths. `expm` also short-circuits exact diagonal matrices;
  see §2.1.
- **Empty**: if either matrix dimension or any batch dimension is zero, the
  function returns an all-empty output of the same stack shape via `zeros_f`,
  with **no driver call**: `expm` `L1/ref_impl_blas.rs:1509-1513`, trig/hyper
  `:1680-1684`. The square check runs **before** the empty test, so an empty
  non-square shape such as `(0, 2)` under `RowMajor` is an `InvalidLayout` error,
  not an empty return. No test covers an empty batch (`n_batch == 0`) or a
  non-square empty shape; every test's zero-size cells are `[0,0]` and `[2,0,0]`
  (e.g. `SHARED/func_f64/expm.rs:349-358`, `SHARED/func_f64/sinm.rs:108-117`).
- **Output layout**: output is allocated with `zeros_f(([n, n].f(), device))`
  (`rstsr-core/src/tensor/creation.rs:2744-2749`; helper
  `tensor_from_col_major_f` `L1/ref_impl_blas.rs:790-798`), i.e. fresh,
  column-major-contiguous per slice, and is converted into a whole-array tensor
  in the device default order (`zeros_f((stack_shape(...), device))` at
  `:1521`, `:1692`). The returned tensor's logical shape matches the input and
  its memory order follows the device default (RowMajor for the default devices).
  No test calls `set_default_order(ColMajor)` for these seven.

### 1.5 Errors and panics (Q5)

- **Panic vs fallible**: the anchor free function `<family>(a)` runs
  `<family>_f(a).rstsr_unwrap()`; `rstsr_unwrap` panics with
  `"RSTSR Error: {:?}"` (or `"RSTSR Error (backtrace disabled): {:?}"`) on any
  `Err` (`rstsr-common/src/error.rs:105-123`;
  default trait method `L1/traits_def.rs:79-85`). The `_f` twin returns
  `Result<Tensor<T, DeviceBLAS, D>, RSTSRError>`.
- **`InvalidLayout`** (from `rstsr_assert!`/`rstsr_assert_eq!`,
  `rstsr-common/src/error.rs:183-256`): rank<2 (`L1/stack.rs:37-45`) and
  non-square (`L1/ref_impl_blas.rs:1499-1506`, `:1669-1677`). The macros append
  `" : {condition}"` and `" : inner[0] = ... not equal to inner[1] = ..."`
  respectively.
- **`InvalidValue` from GESV** (only `expm`'s Padé solve and `tanm`/`tanhm`'s
  linear solves): `BT/lapack_solve/gesv.rs:76-77` maps LAPACK `info > 0` via
  `map_lapack_info(info, "Lapack GESV")`; the payload is
  `"Lapack GESV (info = {info})"` and `rstsr_error!` prefixes the source
  `file:line: Error::InvalidValue : ` (`BT/util/util_error.rs:15-33`;
  `rstsr-common/src/error.rs:303-320`). `info < 0` → `"Lapack GESV: illegal
  argument in argument {k} (internal bug, please report)"`; the sentinels
  `-1010`/`-1011` → `MemoryError("Lapack GESV: workspace allocation failed")`.
- **Which conditions hit GESV**:
  - `expm`: the Padé system `(V - U) X = 2 U`; if `V - U` is exactly singular,
    GESV returns `info > 0` → `InvalidValue` (module doc
    `L1/blas_impl/expm.rs:13-15`; solve at `BT/matfun/expm.rs:416-432`). Only
    reachable for a singular matrix function denominator; no test.
  - `tanm`: `solve(cosm, sinm)` (`L1/ref_impl_blas.rs:1736-1749`, helper
    `:1617-1626`); `tanhm`: `solve(coshm, sinhm)` (`:1785-1800`). If `cosm` or
    `coshm` is exactly singular, GESV returns `info > 0` → `InvalidValue`. No
    test.
- **No finite checks** on input (NaN/Inf are not rejected); no test.
- **No condition-number estimate / `LinAlgWarning`** for `tanm`/`tanhm` (or
  `expm`'s internal GESV). SciPy's `solve` path emits `LinAlgWarning` when
  `rcond < eps` for `tanm`/`tanhm` (`SCIPY/scipy/linalg/_basic.py:52-57`;
  batched solver threshold at
  `SCIPY/scipy/linalg/src/batched_linalg/_linalg_solve.hpp:15-40`); RSTSR has no
  equivalent. This is a caller-visible difference to note under API accordance.
- See §2.5/§3-§8 for family-specific error differences vs SciPy.

### 1.6 Real/complex and dtype policy (Q6)

- **Dtype never changes**: real `T` → real `T`; complex `T` → complex `T`.
  `Out = Tensor<T, DeviceBLAS, D>` for all seven (§1.2); there is no
  `MatrixFunctionResult` and no real/complex enum for these families.
- **Trig (`cosm`/`sinm`/`tanm`) takes real input via complex arithmetic
  internally**: for real `T`, the bounds require
  `T: BlasFloat + From<T::Real>`, `T::Real: Float + FromPrimitive`,
  `Complex<T::Real>: BlasFloat + From<T>`, and
  `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`
  (`L1/blas_impl/sinm.rs:29-34`, `cosm.rs:29-34`, `tanm.rs:31-36`). The
  implementation calls `expm` on `Complex<T::Real>` and projects/combines back to
  real (`L1/ref_impl_blas.rs:1585-1612`). No user-visible `Complex` output for a
  real input.
- **Hyperbolic (`sinhm`/`coshm`/`tanhm`) and `expm` need only the real driver
  path** when `T` is real: bounds `T: BlasFloat + FromPrimitive`,
  `T::Real: Float`, `DeviceBLAS: LapackDriverAPI<T>`
  (`L1/blas_impl/expm.rs:35-38`, `sinhm.rs:27-30`, `coshm.rs:27-30`,
  `tanhm.rs:30-33`). For `T = Complex<R>`, `T::Real = R` and
  `LapackDriverAPI<T>` is the complex driver; the impls are generic over `T`.
- **dtype restrictions are compile-time**: `T: BlasFloat` (plus
  `FromPrimitive` etc.); integer/bool dtypes do not satisfy them. SciPy's `expm`
  accepts integer inputs and casts to double (`SCIPY/scipy/linalg/_matfuncs.py:309`
  via `_ensure_dtype_cdsz`, `SCIPY/scipy/linalg/lapack.py:1160-1176`);
  the trig/hyperbolic functions call `_asarray_square` and accept integer arrays
  too (promoted by the arithmetic/`expm` dtype handling). RSTSR's typed tensors
  simply do not implement these calls for non-float dtypes.
- **f32/c32**: the implementation is generic over `T` (and has an f32/f64
  coefficient table in `BT/matfun/expm.rs:191-207`), but the conformance suite
  contains only f64/c64 directories (see §1.8 and the Cross-family summary). The effective numeric
  dtypes are the LAPACK scalar set: `f32`, `f64`, `Complex<f32>`, `Complex<f64>`
  (the device GESV driver instantiates only these, e.g.
  `crates-device/rstsr-openblas/src/driver_impl/lapack/solve/gesv.rs:11-12, 116-117`);
  `BlasFloat` also has `f16`/`bf16` impls (`rstsr-blas-traits/src/blas_scalar.rs:56-61`),
  but the LAPACK driver stack does not support them, so those calls do not
  compile. Confirm the intended dtype list in the anchor against the
  `LapackDriverAPI` requirement; do not imply f16/bf16 support.

### 1.7 Device support and feature gating

- Implemented by the six CPU BLAS devices: `rstsr-openblas`, `rstsr-mkl`,
  `rstsr-blis`, `rstsr-aocl`, `rstsr-kml`, `rstsr-accelerate`. Each has
  `#[cfg(feature = "linalg")] pub mod linalg_auto_impl;` at `src/lib.rs:15` and
  symlinks the seven `L1/blas_impl/<family>.rs` files (verified for at least the
  OpenBLAS tree; all six list the modules in `linalg_auto_impl/mod.rs`). The
  `linalg` feature in each device crate enables the `linalg_auto_impl` source
  (`crates-device/rstsr-openblas/Cargo.toml:34-38`; facade forwarding at
  `rstsr/Cargo.toml:97-105`).
- **Not implemented** by `DeviceFaer` (no matfun entries in
  `L1/faer_impl/mod.rs`), `DeviceCpuSerial`, `DeviceCuda`, or `DeviceHip`.
  CUDA and HIP explicitly declare these seven absent in their shared
  path-parity test: `crates-device/rstsr-cuda/tests/entry_develop/test_path_parity.rs:99-117`
  (entries at lines 104-106 and 111-115, reason "declared absent: a matrix
  function, not in the device linalg surface"); no `ExpmAPI` etc. impls exist in
  the CUDA/HIP sources. **Calling on a non-CPU-BLAS device is a compile-time
  trait-bound failure**, not a runtime `UnImplemented`.
- **Feature gate**: the facade's default feature set (`rstsr/Cargo.toml:39`)
  includes `faer` but **not** `linalg`; to use `rt::linalg::<family>` a user must
  enable `linalg` plus one of `openblas`, `mkl`, `blis`, `aocl`, `kml`,
  `accelerate` (`rstsr/Cargo.toml:54-59, 97-105`). Existing user docs already
  state CPU BLAS only (`rstsr/src/docs/array_api_standard_extension.md:80-86`;
  `rstsr/src/docs/cheatsheet_linalg.md:109-110`).
- The six devices share the same Rust source; any numeric differences among them
  come only from the linked BLAS/LAPACK implementation (GESV and matmul), not
  from branch logic.

### 1.8 Shared implementation map and cost summary (Q4 preview)

- `L1/blas_impl/<family>.rs` → device-facing `blas_impl_<family>_f` → `L1/ref_impl_blas.rs`
  → `BT/matfun/expm.rs`.
- Call graph and number of `expm` evaluations per matrix slice:

| family | code path | `expm` calls (real input) | `expm` calls (complex input) | GESV |
| --- | --- | --- | --- | --- |
| `expm` | `ref_impl_matfun_expm_f` → `expm_kernel` | 1 real | 1 complex | 1 (Padé solve) |
| `cosm` | trig pair → `cos_sin` | 1 complex (`expm(iA)`) | 2 complex (`±iA`) | 0 |
| `sinm` | trig pair → `cos_sin` | 1 complex | 2 complex | 0 |
| `tanm` | trig pair → `cos_sin` → `solve` | 1 complex + real GESV | 2 complex + complex GESV | 1 |
| `coshm` | hyper pair + average | 2 real (`±A`) | 2 complex | 0 |
| `sinhm` | hyper pair + difference | 2 real (`±A`) | 2 complex | 0 |
| `tanhm` | hyper pair → `solve` | 2 real + real GESV | 2 complex + complex GESV | 1 |

  (All paths are in `L1/ref_impl_blas.rs:1487-1800`; `expm` is called per slice,
  and batch slices run sequentially, so multiply by `n_batch`.)
- Unlike the Schur-based families, none of these calls
  `ref_impl_matfun_stack_f` (the Schur path, `L1/ref_impl_blas.rs:1274-1456`);
  all use the dedicated `expm`/trig/hyper paths.
- Shared numerical pieces: `matmul_tight` (`BT/matfun/mod.rs:96-117`, col-major
  tight matrices through the device's matmul), `is_complex_dtype`
  (`BT/matfun/mod.rs:42-48`), `into_scalar_keep_real` (`BT/matfun/mod.rs:93-94`).

## expm

### 2.1 Call forms, output, ownership, shape (Q1-Q3, Q6)

- Trait `ExpmAPI` (row `L1/traits_def.rs:47`), `_f` row `:102`, anchor row `:153`;
  impls at `L1/blas_impl/expm.rs:45-67`, `Out` at `:59`; bounds at `:35-38`
  (`T: BlasFloat + FromPrimitive`, `T::Real: Float`,
  `DeviceBLAS: LapackDriverAPI<T>`).
- Shared call forms/ownership/shape/dtype rules apply unchanged (§1.2-§1.6);
  output is a fresh `Tensor<T, DeviceBLAS, D>` in device default order, never a
  `MatrixFunctionResult`. `4×4` and other layouts: 1×1 is handled specially.
- Device-facing `blas_impl_expm_f` is at `L1/blas_impl/expm.rs:34-42`; its
  module documentation is `:1-25` (not rendered in `rstsr-linalg-traits`).

### 2.2 Method and numerics (Q4)

**Kernel structure** (`L1/ref_impl_blas.rs:1455-1532`; `BT/matfun/expm.rs:465-509`):

1. The per-slice buffer is tight column-major; non-tight slices (including the
   second and later 1×1 batch slices, because of the offset test) are copied to
   column-major with `to_contig_f(ColMajor)`
   (`L1/ref_impl_blas.rs:1455-1465` helper `matfun_slice_is_tight_at_origin`,
   `:1469-1485`; `expm.rs:465-477`).
2. `n == 1`: returns `exp(a[0])` directly, no driver call (`expm.rs:478-480`;
   also uses `into_scalar_keep_real`, `BT/matfun/mod.rs:93-94`).
3. Exact diagonal matrices (bandwidth scan `lb == 0 && ub == 0`): returns the
   diagonal `exp(a_ii)` (`expm.rs:481-488`; scan `:20-56`).
4. Triangular slices (identified by `bandwidth_scan`, `expm.rs:22-56`; bypass
   flag at `:489-498`) run the same Padé scaling-and-squaring, with a
   diagonal/first-off-diagonal refresh after each squaring step (§2.2, §2.5C).
5. General scaling-and-squaring Padé:
   - degree/scaling selection `pick_pade_structure` (`expm.rs:172-296`);
   - `pade_uv` builds `U`, `V` (`expm.rs:330-413`);
   - `solve_uv` solves `(V - U) X = 2U` by `?GESV` and returns `R = I + X`
     (`expm.rs:416-432`);
   - `expm_kernel` does `s` squarings (`r = r * r`, `expm.rs:502-507`), applying
     `apply_refresh` for triangular inputs when `s > 0` (`:504-506`).
6. Peak work: `A², A⁴, A⁶` plus `A⁸/A¹⁰` norm computations, several matrix
   products for Padé, one GESV, and `s` matrix multiplications for squaring.
   All matrix products go through `matmul_tight` (`BT/matfun/mod.rs:96-117`).

**Degree/scaling selection** (`BT/matfun/expm.rs:172-296`) — a port of SciPy's
`pick_pade_structure_d`/`_s` (`SCIPY/scipy/linalg/src/batched_linalg/_matfuncs_expm.c:448-678`
and `:214-446`):

- Thresholds `theta = [1.495585217958292e-2, 2.539398330063230e-1,
  9.504178996162932e-1, 2.097847961257068, 4.25]` (`expm.rs:183-189`; SciPy
  `_matfuncs_expm.c:465-474`).
- Coefficient tables: f64
  `[1.1191048088221578e-11, 1.1167770708198077e-6, 4.9826124310493469e-1, 6.56628625e5, 1.2573361865339437e19]`
  and an f32 table (`expm.rs:191-207`); SciPy's f64 table is at
  `_matfuncs_expm.c:465-474` and its f32 table at `:231-240` (the exact tables
  are mirrored there).
- Uses exact 1-norms of `A²`, `A⁴`, `A⁶` (`expm.rs:216-218`) and of `A⁸`, `A¹⁰`
  (`:239`, `:256`), via the col-major 1-norm `norm1` (`:59-72`; SciPy `dnorm1`
  at `_matfuncs_expm.c:32-43`). The scaled-degree measures are
  `d4 = ||A⁴||₁^(1/4)`, `d6 = ||A⁶||₁^(1/6)`, `d8 = ||A⁸||₁^(1/8)`,
  `d10 = ||A¹⁰||₁^(1/10)`; `eta0 = eta1 = max(d4,d6)`,
  `eta2 = max(d6,d8)`, `eta3 = max(d8,d10)`, `eta4 = min(eta2,eta3)`
  (`expm.rs:220-262`).
- With the running vector `w` initially `|A|·1` and the spin ratios below,
  `m = 3` when `eta0 < theta0` and the `|A|⁷` spin ratio passes;
  `m = 5` when `eta1 < theta1` and the `|A|¹¹` ratio passes; `m = 7` when
  `eta2 < theta2` and the `|A|¹⁵` ratio passes; `m = 9` when `eta2 < theta3` and
  the `|A|¹⁹` ratio passes; otherwise `m = 13` with
  `s = ceil(log2(eta4 / theta4))` and an extra `lm` from the `|A|²⁷` ratio
  (`expm.rs:224-295`; SciPy `_matfuncs_expm.c:488-649`). The `m`-small cases have
  `s = 0`; only `m = 13` can have `s > 0`.
- For the chosen `s`, `A`, `A²`, `A⁴`, `A⁶` are rescaled by `2^{-s}`, `2^{-2s}`,
  `2^{-4s}`, `2^{-6s}` (`expm.rs:264-294`); `A⁸`/`A¹⁰` are not needed by the
  `m = 13` Padé formula.
- `usize_ceil_log2(ratio, div, cap)` is at `expm.rs:104-116`; it returns `0` for
  `ratio <= 0` or **non-finite** ratios (`:106-112`, unit-tested at `:548-556`,
  including `inf`/`NaN` → 0).

**Padé U/V and solve**:

- Coefficient tables/m=3,5,7,9,13 branch logic at `expm.rs:346-410`; for m=13 the
  code forms `A¹²`, etc. from the scaled powers inside the branch (it does not
  store `A¹⁰`). The formulas are the standard Al-Mohy–Higham/SciPy `b`-coefficient
  layout.
- `solve_uv` solves `(V - U) X = 2U` by GESV and forms `R = I + X`
  (`expm.rs:416-432`; GESV mapping at `BT/lapack_solve/gesv.rs:76-77`).
- Unit tests inside the module: `bandwidth_scan`/`norm1`/`sinch_div`/`spin`
  helpers and `usize_ceil_log2` at `expm.rs:513-602` (including the `inf`/`NaN`
  log2 test at `:548-556`).

**Triangular refresh**: `apply_refresh` (`expm.rs:441-460`) is called after each
squaring step for triangular slices when `s > 0` (`expm.rs:502-507`); it updates
the diagonal to `e^{d_i·scale}` and the first off-diagonal to
`e^{...}·off·scale` with `scale = 2^{-(s-k)}` for step `k = 1..=s`. The sinch
factor is `sinch_div` (`expm.rs:134-153`; for complex `T` it uses the Smith
division algorithm, `:143-152`), fed with `e[i+1] - e[i]` already computed from
the exponentiated diagonal; exact `diff == 0` uses the limit `e[i]`.

### 2.3 Error/panic specifics (Q5)

- Rank<2 and non-square: `InvalidLayout` as in §1.4/§1.5; message
  `"expm: matrix a must be square, got {}x{}"` (`L1/ref_impl_blas.rs:1499-1506`).
- Exact singular `V - U`: GESV `info > 0` → `InvalidValue("Lapack GESV (info = N)")`
  (`expm.rs:416-432`; `BT/lapack_solve/gesv.rs:76-77`). No test; SciPy's expm
  error path for this case is also not straightforward (see Open questions
  item 5).
- `expm`'s GESV does **not** emit a condition-number warning.
- No finite check; NaN/Inf propagate (no test).

### 2.4 SciPy counterpart (Q7)

- Signature: `def expm(A)` — **no keyword arguments, no `overwrite_a`, no
  `check_finite`** (`SCIPY/scipy/linalg/_matfuncs.py:216-217`; docstring
  `:218-282`). This is worth stating in the anchor: users coming from SciPy may
  expect `check_finite=False` or `overwrite_a`, which do not exist here.
- Input handling: scalar 1×1 / `<2D` size-1 returns `[[exp(a.item())]]`
  (`_matfuncs.py:292-293`); `<2D` with size > 1 raises
  `LinAlgError('The input array must be at least two-dimensional')` (`:295-296`);
  non-square raises `LinAlgError('Last 2 dimensions of the array must be
  square')` (`:297-298`); empty returns `np.empty_like` of the computed dtype
  (`:300-303`); 1×1 returns `np.exp` (`:306-307`); dtype cast via
  `_ensure_dtype_cdsz` (`:309`; `SCIPY/scipy/linalg/lapack.py:1160-1176`);
  batched `(..., n, n)` supported via docstring (`_matfuncs.py:218-227`).
- C entry: `matrix_exponential` (`_matfuncs.py:316`); info mapping
  (`:317-332`): ILP64 size → `ValueError`, malloc → `MemoryError`, otherwise
  `RuntimeError("scipy.linalg.expm: Internal LAPACK error during the exponential
  computation (error code {info})")`. RSTSR instead returns
  `InvalidValue("Lapack GESV (info = N)")`.
- Algorithm: same Padé scaling-and-squaring method (SciPy `_matfuncs_expm.c`,
  double kernel `matrix_exponential_d` at `:2442-2585` (slice loop and refresh);
  degree selection
  `:448-678`).
- **Differences from SciPy**:
  1. **`A⁸`/`A¹⁰` norms**: RSTSR computes exact 1-norms for all `n`
     (`expm.rs:238-259`; module doc `:4-6`); SciPy switches to `dnorm1est` at
     `n >= 400` (`_matfuncs_expm.c:548-551` and `:599-602`, guarded by
     `n < 400` at `:543` and `:594`; docstring `_matfuncs.py:244-246`). The RSTSR tests deliberately include an `n=400`
     nilpotent-chain case (`SHARED/func_f64/expm.rs:220-254`) noted as "the
     estimator boundary at `n = 400`", so the exact-norm behavior is covered.
  2. **No overflow fallback** (see §2.5).
  3. **Spin orientation** (see §2.5).
  4. **Triangular sinch formula** (see §2.5).
- SciPy sparse matrices are rejected by the array-namespace/sandwich wrapper
  (`_matfuncs.py:288` → `SCIPY/scipy/_lib/_array_api.py:1346-1377`,
  `scipy/_lib/_array_api_override.py:44-49`); sparse `expm` is a separate
  function (`SCIPY/scipy/sparse/linalg/_matfuncs.py:552-599`). RSTSR is a dense
  tensor API with no sparse type.
- SciPy's 1×1 result is a (1,1) array; RSTSR's 1×1 result is a (1,1) tensor.
  RSTSR rejects rank-0 and rank-1 inputs entirely (§1.4); SciPy has the
  scalar/1-D size-1 carve-out above.

### 2.5 Surprises, test coverage, stale docs (Q8)

**A. Spin orientation discrepancy (source-derived; not runtime-verified; likely
porting bug).** The degree/scaling estimator's matvec helper is

- `abs_matvec(abs_a, x, out, n)` computes `out[i] = Σ_j abs_a[i + j*n] * x[j]`
  (`BT/matfun/expm.rs:74-82`; doc comment "`out = |A| x`"), and
  `spin_chain` applies it `2k` times to the running vector (`:84-94`), with `w`
  initialized to ones (`:209-213`). `spin_chain`'s doc calls this "SciPy's
  loop" (`:84-85`), which is the tell: SciPy's loop uses `|A|^T`. On the tight
  **column-major** buffer,
  `abs_a[i + j*n] = |A_{i,j}|`, so `w = |A|ᵖ·1` (p ∈ {7,11,15,19,27}) is the
  **row-sum vector**, not a 1-norm estimate.
- SciPy's C code initializes `work_arr` to ones and repeatedly calls
  `dgemv("T", absA, ...)` (`_matfuncs_expm.c:488-491`, `:508-514`, `:527-533`,
  `:556-563`, `:573-580`, `:632-639`), i.e. `w ← |A|^T·w`, whose entries are
  **column sums**; its `normA` (`:490-491`) is the max column sum, the 1-norm of
  `|A|`. `BLAS_FUNC(dgemv)` is the Fortran/CBLAS column-major `dgemv`
  (`SCIPY/scipy/_build_utils/src/scipy_blas_defines.h:51-62`), so `'T'` really is
  transpose. The spin checks are supposed to estimate the 1-norm ratios used by
  the `coeff` tables (the `d4`/`d6`/`d8`/`d10` measures themselves use the true
  1-norm `norm1`).
- Consequence: for non-symmetric matrices, the Rust criteria use
  `max row sum(|A|ᵖ) / max row sum(|A|)` where SciPy uses
  `max col sum(|A|ᵖ) / max col sum(|A|)`. This can change the chosen `(m, s)`.
  Supporting evidence that the codebase elsewhere treats the 1-norm as the
  column-sum norm: the unit test `test_norm1` (`BT/matfun/expm.rs:533-541`)
  asserts `norm1([[1, -2], [3, 4]]) = 6` (column sums 4 and 6; the row sums are
  3 and 7), and `bandwidth_scan`'s test (`:517-531`) also fixes the column-major
  indexing. The spin helper is the outlier.
  A concrete example (a 5×5 real matrix; entries rounded to 8 decimals):

  ```
  [[ 0.02147306,  0.07085402,  0.01055892,  0.04651577, -0.07858268],
   [-0.01769761,  0.08528838,  0.00965492,  0.04996394, -0.02345122],
   [ 0.10759282, -0.05391221, -0.06640364, -0.10875849,  0.02451982],
   [-0.01119810,  0.06949970, -0.03911251, -0.13017824,  0.00350410],
   [-0.07392097, -0.05403654,  0.08719698,  0.03735307, -0.03808784]]
  ```

  Both orientations skip `m=3` (`eta0 ≈ 0.253 > theta0 ≈ 0.0150`); the `m=5`
  spin ratio is 0.899 with row sums (so Rust's criteria accept `m=5`, `s=0`)
  but 1.040 with column sums (SciPy rejects `m=5` and selects `m=7`, `s=0`;
  `eta2 ≈ 0.252 < theta2 ≈ 0.950`). *Derived*: I reimplemented
  both criteria in Python; the reimplementation reproduces **every** `(m,s)`
  asserted by `test_expm_degree_arms` for the symmetric f64 `BIG` fixture
  (`SHARED/func_f64/expm.rs:17-45,154-180`), its c64 variant
  (`SHARED/func_c64/expm.rs:139-180`), and the 26-chain
  (`(13,18)`), with either orientation. All those fixtures are symmetric in
  modulus or give the same result under both orientations, so the tests cannot
  distinguish the two implementations.
- **Assessment**: this looks like a real porting mismatch (or at least an
  undocumented deviation from SciPy's `pick_pade_structure` 1-norm estimator). It
  changes degree/scaling choices and hence cost/rounding for general
  non-symmetric matrices, although the primary `eta` thresholds still use true
  1-norms and the error is likely modest in typical cases. Needs maintainer
  confirmation before the anchor says "as SciPy" or documents exact `(m,s)`
  behavior; I did not build/run Rust to observe it. Marked highest-priority open
  item (Open questions item 1).

**B. Missing overflow fallback (source-derived).** SciPy, when the spin estimate
overflows, moves to the next degree (the `<= 1.0` test at `:518`, `:535`, `:565`,
`:582` fails for inf/NaN; comment at `:516-517`) and, if needed, rebuilds the
scaling via `s_norm`/`fallback` (`:607-675`). Rust has
no such path: `pick_pade_structure` computes ratios directly and
`usize_ceil_log2` returns `0` for `inf`/`NaN` (`expm.rs:104-116`, unit test
`:548-556`). For extreme inputs (norms large enough that `|A|ᵖ` overflows), the
Rust result can lose the scaling (or produce spurious `m`/`NaN` propagation)
instead of SciPy's fallback. No test covers large-norm/overflow; the largest
norm test is the nilpotent chain (`2²⁰` entries, `s=18`), which trivially avoids
overflow in the spin vector because the matrix is nilpotent. Include as a
robustness difference and a review item.

**C. Triangular refresh formula differs from SciPy (source-derived).** SciPy's
real double kernel computes the off-diagonal sinch as
`exp(fmax(d_i,d_{i+1})) * -expm1(-|diff|) / |diff|` (and the complex kernels use
`expm1` of the complex difference / a split real/imag formula) to avoid
cancellation and overflow (`_matfuncs_expm.c:2564-2565`, `:2578-2579`; complex
float kernel `:2737-2792`, complex double kernel `:2967-2996`). Rust's
`apply_refresh` passes the already-computed difference
`e[i+1] - e[i]` to `sinch_div`; for real `T`, `sinch_div` is plain division
`num / den` (`expm.rs:134-141`), and for complex `T` it applies Smith's division
to the already-subtracted `num` (`:143-152`). This avoids overflow in the
division but not cancellation/overflow in the numerator when the diagonal
exponents are close and large. The `diff == 0` limit branch is exact, but the
close-but-unequal case is not stabilized the way SciPy's `expm1` form is.
`sinch_div`'s doc (`expm.rs:131-153`) only addresses overflow/underflow in the
complex division itself, not numerator cancellation. No test exercises this corner: the only refresh-exercising
test is the integer-valued nilpotent chain (all diagonal entries zero, `s=18`);
the `T4`/`L4` matrices of `test_expm_triangular_refresh` both compute to
`(m,s)=(13,0)` (derived from the same criteria reimplementation), so `s > 0`
refresh is not entered there.
- Related test-coverage note: `SHARED/func_f64/expm.rs:183-218`
  (`test_expm_triangular_refresh`) is misnamed relative to what it exercises
  (the `s=0` branch computes the closed form), and
  `SHARED/func_f64/expm.rs:220-254` (`test_expm_nilpotent_scaling`) is the test
  that does enter the refresh branch.

**D. Existing test inventory for `expm`**:
- f64 (`SHARED/func_f64/expm.rs`): `test_expm` fixtures (50-95), relations
  (`96-153`), degree arms (`154-180`), triangular refresh (`183-218`), nilpotent
  scaling (`221-254`), identities (`257-299`), layout and stack (`300-333`),
  owned inputs (`334-347`), zero-size (`349-358`), errors (`361-372`, only
  checks `InvalidLayout` variant for rank<2/non-square).
- c64 (`SHARED/func_c64/expm.rs`): fixtures (18-49), relations (50-138), degree
  arms (139-180), nilpotent scaling (191-222), identities (223-252), layout and
  stack (253-307), owned inputs (308-328), zero-size (329-340), errors (341-367).
- No `f32`/`c32`, no `ColMajor` device-default, no empty batch, no singular/NaN/
  Inf, no GESV error tests.
- `func_validation_f64.py` / `func_validation_c64.py` carry SciPy-generated
  fingerprints/fixtures (e.g. the degree-arm note at
  `SHARED/func_validation_f64.py:835`); they test RSTSR results against SciPy
  numeric values, not the `(m,s)` internals.

**E. Stale/imprecise module docs**:
- `L1/blas_impl/expm.rs` module docs: ownership wording "consumed as scratch only
  as far as the stack conversion goes" (see §1.3) is not accurate for these
  seven; "1x1 slice is scalar `exp`" is accurate; "The accuracy channel is
  silent" is not observable in the public surface (no accuracy report exists).
- "SciPy's scaling-and-squaring Padé, the `_matfuncs_expm.c` port" should be
  qualified with the exact-norm/no-fallback/spin findings if the anchor compares
  to SciPy; the module doc itself says "with the exact 1-norms for every `n`"
  (accurate) but does not mention the missing fallback or orientation.
- `SHARED/func_f64/expm.rs:2` comment says "the nilpotent series cells (the
  estimator boundary at `n = 400`)" — okay as a test description, but remember
  RSTSR does not use the estimator.

## sinm

### 3.1 Call forms and output (Q1-Q3, Q6)

- Trait `SinmAPI` (`L1/traits_def.rs:65`), `_f` row `:120`, anchor row `:171`;
  impls at `L1/blas_impl/sinm.rs:40-63`, `Out` at `:55`; bounds `:29-34`
  (`T: BlasFloat + From<T::Real>`, `T::Real: Float + FromPrimitive`,
  `Complex<T::Real>: BlasFloat + From<T>`,
  `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`).
- Shared call forms/ownership/shape/dtype rules apply (§1.2-§1.6); output is
  `Tensor<T, DeviceBLAS, D>`, real in → real out, complex in → complex out.
  `sinm` has no GESV and no special 1×1/diagonal/triangular shortcut: even a 1×1
  is routed through `expm(iA)` inside `ref_impl_matfun_trig_stack_f`.
- Device-facing `blas_impl_sinm_f` at `L1/blas_impl/sinm.rs:28-36`.

### 3.2 Method (Q4)

- `sinm` shares `ref_impl_matfun_trig_stack_f` and `ref_impl_matfun_cos_sin_raw_f`
  with `cosm`/`tanm` (`L1/ref_impl_blas.rs:1554-1703`). For each slice, the
  trig pair computes `Ai = iA` by component swap `Complex::new(-z.im, z.re)`
  (`:1557-1563`), calls `eia = expm(Ai)` (`:1564-1567`); for complex `T` it also
  calls `emia = expm(-Ai)` (`:1569-1578`). Real `T` uses one `expm` call.
- Then `cos_sin_raw_f` (`:1585-1612`):
  - complex `T`: `cos = 0.5(eia + emia)`, `sin = -0.5i(eia - emia)`
    (implemented as `Complex::new(half*d.im, -half*d.re)` from the difference
    `d = eia - emia`, `:1595-1609`);
  - real `T`: `cos = Re(eia)`, `sin = Im(eia)` (`:1601-1605`).
  `sinm` takes the `sin` result; `cosm` takes `cos`; `tanm` solves with both.
- Output is built in a column-major buffer and converted via
  `tensor_from_col_major_f` (`:1645-1650`); batch walk at `:1655-1703`.
- Mathematical identity: `sin(A) = (e^{iA} - e^{-iA})/(2i)` (complex) and
  `Im(e^{iA})` (real); RSTSR's branch choice matches SciPy's.

### 3.3 Errors and dtype edge cases (Q5-Q6)

- Only `InvalidLayout` (rank<2, non-square; message
  `"sinm: matrix a must be square, got {}x{}"`, name at
  `L1/ref_impl_blas.rs:1729`). No GESV, no singular path, no finite checks.
- Real input performs complex `expm` internally and projects `Im` back to real
  `T`; no complex output leaks. For `T = f32`, the internal work is `c32`; for
  `T = c64`, complex `expm` path (two calls).

### 3.4 SciPy counterpart (Q7)

- SciPy `sinm(A)`: decorators at `SCIPY/scipy/linalg/_matfuncs.py:485-486`
  (`xp_capabilities` + `@_apply_over_batch(('A', 2), signature="(i,i)->(i,i)",
  as_numpy=True)`), body at `:487-524`: `return _maybe_real(expm(1j*A).
  imag, A)` for real/complex; for complex, `-0.5j * (expm(1j*A) -
  expm(-1j*A))` (`:520-524`). This is the same algebra as RSTSR's
  one-call/two-call selection.
- `_maybe_real` (`_matfuncs.py:64-95`) is effectively a no-op for these
  compositions (the computed real result already matches `A`'s realness);
  RSTSR omits it with no behavior change.
- Batch/dimension handling: the batch decorator requires core ndim ≥ 2 and
  broadcasts leading dims (`SCIPY/scipy/_lib/_util.py:1304-1390`); 1-D input
  raises `ValueError("Argument `A` has 1 dimensions, but at least 2 dimension(s)
  is/are required.")`; square check via `_asarray_square` (`_matfuncs.py:40-61`,
  `ValueError('expected square array_like input')`). RSTSR requires rank ≥ 2
  and square at the stack layer, with `InvalidLayout`; no leading-dim
  broadcasting because the input is a single tensor (batch shape must match
  output shape exactly).
- Integer inputs are accepted by SciPy and converted to floating dtype; RSTSR
  requires `T: BlasFloat` (integer tensors do not implement it).
- Sparse input is rejected by SciPy's array-namespace wrapper (same path as
  `expm`, `_matfuncs.py:485-486`); no sparse in RSTSR.
- No GESV in `sinm`; no singularity error.

### 3.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/sinm.rs`: fixtures (27-66), relations (67-84), batch and
  layout (85-107), zero-size (108-117). c64 `SHARED/func_c64/sinm.rs`: fixtures
  (27-62), relations (63-82), batch/layout (83-136), zero-size (137).
- Tests include 1×1 cells in fixtures for both f64 and c64; the batch/layout
  tests cover stacked/batched shapes and non-contiguous views; no `ColMajor`
  default, no NaN/Inf, no f32/c32.
- Potential doc caution: since `sinm` of a real tensor still requires
  `LapackDriverAPI<Complex<T::Real>>` bounds, a device that implements only the
  real GESV driver would not compile for `sinm`/`cosm`/`tanm` on real tensors;
  all six CPU BLAS devices satisfy both, and this is the same requirement SciPy
  has via complex `expm`.

## cosm

### 4.1 Call forms and output (Q1-Q3, Q6)

- Trait `CosmAPI` (`L1/traits_def.rs:40`), `_f` row `:95`, anchor row `:146`;
  impls at `L1/blas_impl/cosm.rs:40-63`, `Out` at `:55`; bounds `:29-34`
  (identical to `sinm`).
- Shared call forms/ownership/shape/dtype rules apply; output
  `Tensor<T, DeviceBLAS, D>`, real→real, complex→complex. Shares the trig pair
  machinery with `sinm`/`tanm`; as with `sinm`, no 1×1/diagonal shortcut in the
  public path (the 1×1 case flows through `expm(iA)`).
- Device-facing `blas_impl_cosm_f` at `L1/blas_impl/cosm.rs:28-36`.

### 4.2 Method (Q4)

- Same `ref_impl_matfun_trig_expm_pair_raw_f` (`L1/ref_impl_blas.rs:1554-1580`)
  and `ref_impl_matfun_cos_sin_raw_f` (`:1585-1612`) as `sinm`:
  - real `T`: `cosm = Re(expm(iA))` (one complex `expm`);
  - complex `T`: `cosm = 0.5(expm(iA) + expm(-iA))` (two complex `expm`).
- `cosm` entry at `L1/ref_impl_blas.rs:1707-1717`; stack setup `:1655-1703`;
  square error name at `:1714`; output conversion `:1645-1650`.
- No GESV, no singular path.

### 4.3 Errors and dtype edge cases (Q5-Q6)

- Only `InvalidLayout` (rank<2/non-square, message `"cosm: matrix a must be
  square, got {}x{}"`, `L1/ref_impl_blas.rs:1714`). No finite checks.
- Real input still requires the complex driver bound (see §1.6 and `sinm`'s doc
  caution).
- `cosm` has one extra error test vs the other trig/hyperbolic families:
  `SHARED/func_f64/cosm.rs:140-151` covers f64 `cosm` rank<2/non-square
  `InvalidLayout`; c64 `cosm` has no error test.

### 4.4 SciPy counterpart (Q7)

- SciPy `cosm(A)` decorators at `SCIPY/scipy/linalg/_matfuncs.py:443-444`, body
  `:445-482`: for real `A`, `expm(1j*A).real`; for complex `A`,
  `0.5 * (expm(1j*A) + expm(-1j*A))` (`:478-482`). Same algebra as RSTSR.
- Same dimension/batch/square rules as `sinm` (`_apply_over_batch(('A', 2), ...)`
  at `:443`, `_asarray_square` at `_matfuncs.py:40-61`): 1-D `ValueError`,
  non-square `ValueError('expected square array_like input')`, leading batch
  dims broadcast. RSTSR: rank≥2/square `InvalidLayout`, no broadcast.
- `_maybe_real` (`_matfuncs.py:64-95`) no-op for these.
- No GESV, no `LinAlgWarning`.

### 4.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/cosm.rs`: fixtures (28-67), relations (68-94), batch/layout
  (95-127), zero-size (128-139), errors (140-151). c64
  `SHARED/func_c64/cosm.rs`: fixtures (27-62), relations (63-89), batch/layout
  (90-155), zero-size (156).
- 1×1 cells exist in both f64 and c64 fixtures; batch/layout tests cover stacked
  and non-contiguous views; no ColMajor default/NaN/Inf/f32/c32.

## tanm

### 5.1 Call forms and output (Q1-Q3, Q6)

- Trait `TanmAPI` (`L1/traits_def.rs:73`), `_f` row `:128`, anchor row `:179`;
  impls at `L1/blas_impl/tanm.rs:42-65`, `Out` at `:57`; bounds `:31-36`
  (same trig bounds, including complex driver for real `T`).
- Shared call forms/ownership/shape/dtype rules apply (real→real,
  complex→complex). Unlike `sinm`/`cosm`, `tanm` calls GESV for every slice,
  including 1×1.

### 5.2 Method (Q4)

- `tanm` entry `L1/ref_impl_blas.rs:1736-1749`: computes the trig pair
  (`cosm` and `sinm` values) via the shared path, then calls
  `ref_impl_matfun_trig_solve_raw_f` (`:1617-1626`) with `a = cosm`, `b = sinm`.
  That helper calls `?GESV` on `(cosm, sinm)` and returns the solution buffer
  (`:1617-1626`; GESV wrapper details in `BT/lapack_solve/gesv.rs`).
- Cost: real `T` → one complex `expm(iA)` + one real GESV; complex `T` → two
  complex `expm` + one complex GESV.
- For a real `T`, `cosm`/`sinm` are projected to real before GESV (the
  `cos_sin_raw_f` real branch), so the GESV is on real matrices.
- The 1×1 path still solves `cos(a) x = sin(a)` via LAPACK (no scalar
  short-circuit), so a 1×1 with `cos(a) = 0` produces a GESV singular error.

### 5.3 Errors and dtype edge cases (Q5-Q6)

- `InvalidLayout` for rank<2/non-square (`"tanm: matrix a must be square, got
  {}x{}"`, `L1/ref_impl_blas.rs:1743`).
- **Singular `cosm`** (i.e. `cos(A)` singular) → GESV `info > 0` →
  `InvalidValue("Lapack GESV (info = N)")` (`:1617-1626`;
  `BT/lapack_solve/gesv.rs:76-77`). No test.
- No rcond/`LinAlgWarning`; SciPy's `solve` can warn for ill-conditioned
  `cosm` (`SCIPY/scipy/linalg/_basic.py:52-57`; batched solver at
  `SCIPY/scipy/linalg/src/batched_linalg/_linalg_solve.hpp:15-40`). Include this
  in the anchor as an API-accordance caveat.
- No finite check.

### 5.4 SciPy counterpart (Q7)

- SciPy `tanm(A)` decorators at `SCIPY/scipy/linalg/_matfuncs.py:527-528`, body
  `:529-565`: `_maybe_real(A, solve(cosm(A), sinm(A)))` (`:564-565`); the
  docstring says "This routine uses expm to compute the matrix exponentials."
  (`:533`), and the batch decorator is
  `@_apply_over_batch(('A', 2), signature="(i,i)->(i,i)", as_numpy=True)`.
- `solve` error paths (`SCIPY/scipy/linalg/_basic.py`):
  - 2-D/batched path: `LinAlgError(f"A singular matrix detected: slice(s)
    {singular} are singular.")`, where `singular` is the list of failing slice
    indices (`_basic.py:44-47`);
  - scalar-size-1 path: `a_is_scalar = a1.size == 1` (`:232`), error
    `"A singular matrix detected."` (`:247-249`);
  - ill-conditioned warning `LinAlgWarning` (`:52-57`).
  RSTSR has one error class (`InvalidValue` with GESV info), no warning, and no
  1×1 scalar/message special case.
- Dimension/batch/square rules as in `sinm`/`cosm`.
- SciPy `solve` uses LAPACK `gesv`-equivalents per batch slice; RSTSR uses GESV
  per slice (`L1/ref_impl_blas.rs:1617-1626`).
- Finite-input nuance: SciPy's `solve` defaults to `check_finite=True`
  (`_basic.py:61-63`), so `tanm`/`tanhm` on a non-finite input may raise
  `ValueError` from that inner `solve` even though `expm` itself has no
  `check_finite` parameter; RSTSR performs no finite check (not runtime-verified).

### 5.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/tanm.rs`: fixtures (21-55), relations (56-76), batch/layout
  (77-99), zero-size (100). c64 `SHARED/func_c64/tanm.rs`: fixtures (27-55),
  relations (56-69), batch/layout (70-123), zero-size (124).
- 1×1 cells in the fixtures (both dtypes); no singular-`cosm` test, no
  ill-conditioning test, no ColMajor default/NaN/Inf/f32/c32.
- Note: `blas_impl/tanm.rs` module docs quote SciPy's error as
  "`LinAlgError: A singular matrix detected`" (`L1/blas_impl/tanm.rs:1-20`);
  SciPy's actual message differs between the batched and scalar-size-1 paths
  (see §5.4), and RSTSR raises `InvalidValue`. Do not reproduce that quote as a
  literal SciPy message in the anchor.

## coshm

### 6.1 Call forms and output (Q1-Q3, Q6)

- Trait `CoshmAPI` (`L1/traits_def.rs:41`), `_f` row `:96`, anchor row `:147`;
  impls at `L1/blas_impl/coshm.rs:37-59`, `Out` at `:51`; bounds `:27-30`
  (`T: BlasFloat + FromPrimitive`, `T::Real: Float`,
  `DeviceBLAS: LapackDriverAPI<T>`). No complex driver bound needed for real
  `T`.
- Shared call forms/ownership/shape/dtype rules apply; output
  `Tensor<T, DeviceBLAS, D>`; real→real, complex→complex.

### 6.2 Method (Q4)

- Hyperbolic pair `ref_impl_matfun_hyper_expm_pair_raw_f`
  (`L1/ref_impl_blas.rs:1538-1548`) computes `ea = expm(A)` and `ema = expm(-A)`.
- `coshm` entry `L1/ref_impl_blas.rs:1752-1765`: `0.5 * (ea + ema)` (`:1761-1763`);
  stack at `:1655-1703`, output conversion `:1645-1650`.
- Cost: 2 `expm` calls per slice (real or complex), no GESV.
- 1×1 input still runs `expm` on the 1×1 slices (which internally takes the
  scalar `exp` shortcut) and averages; no separate scalar shortcut at the
  `coshm` level.

### 6.3 Errors and dtype edge cases (Q5-Q6)

- Only `InvalidLayout` (rank<2/non-square, `"coshm: matrix a must be square, got
  {}x{}"`, `L1/ref_impl_blas.rs:1758`). No GESV, no finite checks.
- For real `T`, no complex work: `expm(±A)` are real.

### 6.4 SciPy counterpart (Q7)

- SciPy `coshm(A)` decorators at `SCIPY/scipy/linalg/_matfuncs.py:568-569`, body
  `:570-606`: `0.5 * (expm(A) + expm(-A))` (`:605-606`).
- Batch/dimension/square rules as the other trig/hyperbolic families
  (`_apply_over_batch(('A', 2), ...)` at `:568`, `_asarray_square` at
  `_matfuncs.py:40-61`).
- `_maybe_real` no-op. No GESV/warning.
- Integer inputs accepted by SciPy, not by RSTSR.

### 6.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/coshm.rs`: fixtures (27-66), relations (67-87),
  batch/layout (88-110), zero-size (111). c64 `SHARED/func_c64/coshm.rs`:
  fixtures (27-62), relations (63-90), batch/layout (91-144), zero-size (145).
- 1×1 cells in both fixtures; no error cell, no singular/NaN/Inf/ColMajor/f32.

## sinhm

### 7.1 Call forms and output (Q1-Q3, Q6)

- Trait `SinhmAPI` (`L1/traits_def.rs:64`), `_f` row `:119`, anchor row `:170`;
  impls at `L1/blas_impl/sinhm.rs:37-59`, `Out` at `:51`; bounds `:27-30`
  (same as `coshm`).
- Shared call forms/ownership/shape/dtype rules apply; output
  `Tensor<T, DeviceBLAS, D>`; real→real, complex→complex.

### 7.2 Method (Q4)

- Same hyperbolic pair as `coshm`: `ea = expm(A)`, `ema = expm(-A)`
  (`L1/ref_impl_blas.rs:1538-1548`).
- `sinhm` entry `L1/ref_impl_blas.rs:1768-1781`: `0.5 * (ea - ema)` (`:1777-1779`);
  stack at `:1655-1703`; output conversion `:1645-1650`.
- Cost: 2 `expm` calls per slice; no GESV.
- 1×1 handled via the underlying scalar `expm` shortcut, then subtracted.

### 7.3 Errors and dtype edge cases (Q5-Q6)

- Only `InvalidLayout` (rank<2/non-square, `"sinhm: matrix a must be square, got
  {}x{}"`, `L1/ref_impl_blas.rs:1774`). No GESV, no finite checks.
- For real `T`, no complex work (both `expm` calls are real).

### 7.4 SciPy counterpart (Q7)

- SciPy `sinhm(A)` decorators at `SCIPY/scipy/linalg/_matfuncs.py:609-610`, body
  `:611-647`: `0.5 * (expm(A) - expm(-A))` (`:646-647`).
- Batch/dimension/square rules as the other trig/hyperbolic families
  (`_apply_over_batch(('A', 2), ...)` at `:609`; `_asarray_square` at
  `_matfuncs.py:40-61`).
- `_maybe_real` no-op; no GESV/warning.
- Integer inputs accepted by SciPy, not by RSTSR.

### 7.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/sinhm.rs`: fixtures (27-66), relations (67-84),
  batch/layout (85-107), zero-size (108). c64 `SHARED/func_c64/sinhm.rs`:
  fixtures (27-62), relations (63-81), batch/layout (82-135), zero-size (136).
- 1×1 cells in both; no error cell, no singular/NaN/Inf/ColMajor/f32.

## tanhm

### 8.1 Call forms and output (Q1-Q3, Q6)

- Trait `TanhmAPI` (`L1/traits_def.rs:72`), `_f` row `:127`, anchor row `:178`;
  impls at `L1/blas_impl/tanhm.rs:40-62`, `Out` at `:54`; bounds `:30-33`
  (same as `coshm`/`sinhm`, real driver only for real `T`).
- Shared call forms/ownership/shape/dtype rules apply; output
  `Tensor<T, DeviceBLAS, D>`; real→real, complex→complex.

### 8.2 Method (Q4)

- `tanhm` entry `L1/ref_impl_blas.rs:1785-1800`: computes the hyperbolic pair
  (`coshm`, `sinhm` values), then solves `coshm · X = sinhm` via the real or
  complex GESV (`ref_impl_matfun_trig_solve_raw_f`, `:1617-1626`).
- Cost: real `T` → two real `expm` + one real GESV; complex `T` → two complex
  `expm` + one complex GESV.
- Unlike `tanm`, no complexification is needed for real `T`; only
  `LapackDriverAPI<T>` is required.
- 1×1 still goes through GESV; `cosh(a) > 0` for real finite `a`, so a real
  1×1 `tanhm` is always nonsingular; a complex 1×1 with `cosh(a) = 0` would hit
  the singular GESV path.

### 8.3 Errors and dtype edge cases (Q5-Q6)

- `InvalidLayout` for rank<2/non-square (`"tanhm: matrix a must be square, got
  {}x{}"`, `L1/ref_impl_blas.rs:1791`).
- Singular `coshm` → GESV `info > 0` → `InvalidValue("Lapack GESV (info = N)")`
  (`:1785-1800`, `:1617-1626`). No test.
- No rcond/`LinAlgWarning`; SciPy's `solve` can warn for ill-conditioned
  `coshm` (`SCIPY/scipy/linalg/_basic.py:52-57`).
- No finite checks.

### 8.4 SciPy counterpart (Q7)

- SciPy `tanhm(A)` decorators at `SCIPY/scipy/linalg/_matfuncs.py:650-651`, body
  `:652-688`: `_maybe_real(A, solve(coshm(A), sinhm(A)))` (`:686-688`).
- Batch/dimension/square rules as the other trig/hyperbolic families
  (`_apply_over_batch(('A', 2), ...)` at `:650`; `_asarray_square` at
  `_matfuncs.py:40-61`).
- `solve` error/warning paths identical to `tanm` (§5.4).
- `_maybe_real` no-op; integer inputs accepted by SciPy, not RSTSR.

### 8.5 Tests and surprises (Q8)

- f64 `SHARED/func_f64/tanhm.rs`: fixtures (21-56), relations (57-77),
  batch/layout (78-100), zero-size (101). c64 `SHARED/func_c64/tanhm.rs`:
  fixtures (27-55), relations (56-69), batch/layout (70-123), zero-size (124).
- 1×1 cells in both fixtures (complex 1×1 only if `cosh(a) != 0`); no singular
  test, no error cell, no ColMajor/NaN/Inf/f32.
- Module doc `L1/blas_impl/tanhm.rs:1-20` quotes SciPy's singular message
  loosely; same caution as for `tanm` (§5.5).

## Cross-family summary

- **Public API uniformity**: all seven are trait + panic anchor + fallible `_f`
  with four input forms and `Out = Tensor<T, DeviceBLAS, D>`; no options, no
  dtype change, no result enum. Rows: table in §1.1. `ExpmAPI` is the only one of
  the seven (and of all 38 traits) missing from the user-facing prelude
  (`L1/prelude.rs:1-9`; see §0.1 item 9).
- **Docs attachment**: all 21 docs cells in the three `duplicate!` tables are
  `[]` at HEAD; no `L1/docs/<family>.md` files exist; all seven coverage rows are
  `todo` (`doc_coverage.csv:26,27,33,50,51,58,59`). `blas_impl` module docs are
  not rendered in `rstsr-linalg-traits` (not in `L1/lib.rs:4-11`), so the anchors
  need fresh authored docs, not a copy of module text. The existing module docs
  contain useful algorithm summaries but also the stale ownership wording and
  the loose SciPy singular-message quote noted above.
- **Ownership**: none of the seven ever mutates input data for any accepted form
  (`&`, view, owned, `TensorMut`); outputs are always freshly allocated. This
  should be stated explicitly in all seven anchors. Note that the blas_impl
  modules' generic scratch wording is also inaccurate for the Schur-form matrix
  functions: `L1/ref_impl_blas.rs:1274-1456` only takes `.view()` of the
  converted input (`:1324`, `:1333`) and never calls `clone_to_mut` either.
- **Shape/order/batch**: rank≥2, square matrix, device-default matrix-axis
  convention, output shape = input shape, no broadcast, output device-order
  contiguous, empty short-circuits before any driver call but after the square
  check, rank<2/non-square → `InvalidLayout`, 1×1 allowed. Empty batch and
  non-square-empty untested. The square message uses the family name
  (`"<family>: matrix a must be square, got {}x{}"`; for `expm`, literal
  `"expm:"`).
- **Methods**: `expm` = SciPy-style scaling-and-squaring Padé; `cosm`/`sinm` =
  Re/Im of `expm(iA)` (real) or half-sum/difference of `expm(±iA)` (complex);
  `tanm` = GESV solve of `(cosm, sinm)`; `sinhm`/`coshm` = half `expm(±A)`;
  `tanhm` = GESV solve of `(coshm, sinhm)`. Cost in `expm` calls and GESV is in
  §1.8. No Schur decomposition, no `funm`/`sqrtm` machinery.
- **SciPy parity**: signatures are positional-only in effect (`expm(A)` has no
  kwargs; trig/hyperbolic take `A`); batch semantics via `_apply_over_batch`,
  square checks via `_asarray_square`, real/complex branch selection matches;
  dtype casting from integers is SciPy-only; sparse rejected in SciPy; leading
  batch dims broadcast in SciPy but not in RSTSR. Error classes differ:
  SciPy `LinAlgError`/`ValueError` vs RSTSR `InvalidLayout`/`InvalidValue`;
  GESV error message and no warning/`rcond` in RSTSR.
- **Numerical differences from SciPy** (all source-derived, untested):
  (1) spin orientation (`|A|` vs `|A|^T`) — can change `(m,s)` on non-symmetric
  inputs; (2) no overflow fallback; (3) exact `A⁸`/`A¹⁰` norms at all `n`
  (intentional/covered, unlike SciPy's estimator at `n≥400`); (4) triangular
  sinch computed from `e^{d_{i+1}} - e^{d_i}` instead of SciPy's `expm1`-anchored
  formula; (5) no ill-conditioning warning. Items 1, 2, 4 are candidates for
  code review; none is covered by tests.
- **Tests**: 14 conformance files (`SHARED/func_f64/` and `SHARED/func_c64/` for
  the seven; no f32/c32). All have fixtures, relations, batch/layout, zero-size,
  and 1×1 cells in fixtures; error cells only for f64 `expm`/`cosm` and c64
  `expm`; no `ColMajor` default-order tests; no singular/NaN/Inf; no f32/c32;
  no empty-batch/non-square-empty; no refresh with `s>0` except the nilpotent
  chain; orientation-blind `(m,s)` fixtures. Validation fixtures live in
  `SHARED/func_validation_f64.py` / `func_validation_c64.py` and use SciPy
  fingerprints.
- **Devices/features**: CPU BLAS devices only (six shared-source crates); no
  Faer/CUDA/HIP/CpuSerial; compile-time trait bound failure on unsupported
  devices; requires facade `linalg` + CPU BLAS feature; default facade features
  do not enable `linalg`. Existing caller docs already say CPU BLAS only
  (`rstsr/src/docs/array_api_standard_extension.md:80-86`).
- **External docs status**: `book/docs/numpy-cheatsheet.mdx:925-931` rows for the
  seven have empty status cells (other rows are filled); `array_api_standard_extension.md`
  and `cheatsheet_linalg.md` already mention them; no anchors exist.

## Open questions / uncertainties

1. **Spin orientation in `pick_pade_structure` (highest priority)**: Rust
   `abs_matvec` computes `|A| x` (`BT/matfun/expm.rs:74-82`) while SciPy's
   `dgemv("T", ...)` computes `|A|^T x` (`SCIPY/scipy/linalg/src/batched_linalg/_matfuncs_expm.c:488-491, 508-514, 527-533, 556-563, 573-580, 632-639`);
   the Python-criteria example in §2.5 shows `(m,s)` divergence. Is this an
   intentional row-sum estimator or a bug? It is not runtime-verified; the
   existing `(m,s)` fixtures are symmetric/chain cases that cannot distinguish
   the orientations. A maintainer/code-owner decision is needed before the
   anchor claims exact SciPy degree selection.
2. **No overflow fallback** (§2.5B): what does RSTSR actually return for inputs
   whose `|A|ᵖ` spins overflow (and are there any tests)? SciPy has
   `s_norm`/`fallback` (`_matfuncs_expm.c:607-675`); RSTSR only returns 0 from
   `usize_ceil_log2` for non-finite ratios. Behavior at extreme norms is
   unverified; potential robustness gap.
3. **Triangular refresh accuracy** (§2.5C): the Rust sinch uses
   `(e^{d_{i+1}} - e^{d_i})/(d_{i+1} - d_i)` (Smith only for complex division)
   instead of SciPy's `expm1`-anchored formula; corner cases with large/close
   diagonal exponents are untested. How large is the accuracy difference in
   practice? (No run performed.)
4. **`T4`/`L4` triangular test does not exercise `s>0`**: derived from the
   criteria reimplementation that both matrices in
   `SHARED/func_f64/expm.rs:183-218` compute `(m,s)=(13,0)`; only the
   nilpotent-chain test enters `apply_refresh`
   (`:220-254`). Is that intended? (Possibly the fixture was chosen for the
   closed-form values, not for refresh coverage.)
5. **Exact singular `expm` denominator**: `V - U` singular → GESV `InvalidValue`
   in RSTSR. SciPy's C code calls `dgetrf` then `dgetrs("T", ...)` with the same
   `info` (`_matfuncs_expm.c:1600-1601`); the `"T"` is part of a double-transpose
   trick (the RHS and the result are each `swap_cf_d`-ed), so it still forms
   `I + 2 (V-U)^{-1} U` mathematically. Netlib `dgetrs` resets `INFO=0` at entry
   (`LAPACK/SRC/dgetrs.f:158`), so an exact-singularity `info > 0` from `dgetrf`
   may be overwritten and SciPy's Python `RuntimeError` path may be unreachable
   for this case (not verified by compiling/running SciPy). Do not document the
   RSTSR-vs-SciPy error mapping for this case without checking.
6. **Exact singular `tanm`/`tanhm` and ill-conditioning**: no RSTSR tests; RSTSR
   raises `InvalidValue` and never warns; SciPy raises `LinAlgError` (message
   varies between batched and scalar-size-1 paths, `_basic.py:44-47, 232-249`)
   and may emit `LinAlgWarning` (`_basic.py:52-57`; `_linalg_solve.hpp:15-40`).
   How should the anchors describe the difference in API accordance?
7. **SciPy's `_maybe_real`**: `_matfuncs.py:64-95`; it is reportedly a no-op for
   `cosm`/`sinm`/`tanm`/`coshm`/`sinhm`/`tanhm` compositions (RSTSR omits it).
   Unverified by running SciPy; check whether it has any dtype/layout side
   effect worth documenting.
8. **`ExpmAPI` prelude omission** (§0.1 item 9): is it intentional or an
   oversight? Out of docs-only scope. The anchors should not imply that
   `rt::linalg::ExpmAPI` is nameable; either the prelude export is fixed in
   code, or the docs rely on the free function (`rt::linalg::expm`) and avoid
   naming the trait through the facade. (`rstsr_linalg_traits::traits_def::ExpmAPI`
   exists and is usable if a user adds the crate as a dependency; the other six
   traits are exported via `L1/prelude.rs:2-8`.)
9. **Untested dimensions**: f32/c32 have no conformance directory; no device
   default-order `ColMajor` tests; no empty-batch or non-square-empty tests; no
   `TensorMut`-specific mutation test (only view-unchanged and owned-vs-view
   parity for `expm`); error cells only for f64 `expm`/`cosm` and c64 `expm`.
   These become test-coverage gaps, not necessarily doc claims.
10. **Device-specific numerics and GESV mapping**: all six CPU BLAS devices use
    the same source, but linked OpenBLAS/MKL/BLIS/AOCL/KML/Accelerate LAPACK
    versions may differ in exact GESV behavior/pivot choices and thus in the
    `info` values for near-singular cases; no tests cover singular or
    ill-conditioned inputs on any device.
11. **Non-finite inputs**: no finite checks anywhere; NaN/Inf behavior is
    whatever the arithmetic/drivers produce. SciPy's `expm` has no
    `check_finite` parameter either (`_matfuncs.py:216-217`), while `solve`-based
    functions have `check_finite` defaulting to true; the RSTSR anchors should
    avoid claiming finite-input validation.
12. **SciPy batch broadcast vs RSTSR strict shape**: SciPy's
    `_apply_over_batch` supports leading-batch broadcasting
    (`SCIPY/scipy/_lib/_util.py:1304-1390`); RSTSR is a unary single-tensor API
    with no broadcast. Confirm that the anchor state "batch dimensions must
    match exactly; no NumPy-style broadcasting" rather than implying parity.
13. **`book/docs/numpy-cheatsheet.mdx:925-931` empty status cells**: outside this
    report's docs, but a stale/incomplete caller-facing table that the campaign
    may want to align with the new anchors.
14. **Line-number drift**: any citations consumed from the current worktree must
    account for the offsets in §0; re-pin to HEAD before writing docs.

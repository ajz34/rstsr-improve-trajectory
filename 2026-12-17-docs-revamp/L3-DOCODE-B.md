# L3-DOCODE-B: `doc_draft` evidence for `sqrtm`, `logm`, `fractional_matrix_power`, `funm`

Status: all four test files are written and passing on the CPU-BLAS (`DeviceOpenBLAS`) path; this report is ready for the L3 writer. Every output block or quoted output line in §2, §3 and §6 was printed by a test and asserted in that same test (exact `Display`/`Debug` string equality or the `assert_error_body!` payload equality); no output in this report was hand-written or copied from a non-test source. Descriptive table text and cross-references are the worker's synthesis.

Scope discipline: this worker edited ONLY the four files listed in §0 plus a temporary test target `rstsr-linalg-traits/tests/tmp_l3b.rs` (created and then deleted before finishing). No `src/` file, `tests/doc_draft.rs`, `Cargo.toml`, or other family's `doc_draft` file was touched, and no commit, push, fetch, rebase, or worktree operation was performed. No GPU run was made.

> Workspace note: this checkout is shared with concurrent L3 agents. `git status --short` at finish shows other untracked `tests/doc_draft/*.rs` files (`expm.rs`, `cosm.rs`, `sinm.rs`, ...) and modified tracked `src/`/`rstsr/` files that this worker did NOT create or edit. `tests/tmp_l3b.rs` matches the `.gitignore` rule `tmp*`, so it never appeared in `git status`; it is confirmed deleted (`ls rstsr-linalg-traits/tests/tmp_l3*.rs` fails). The four files below are the complete set of changes from this worker.

## 0. At a glance

| Family | File (under `rstsr-linalg-traits/tests/doc_draft/`) | Lines | Tests | sha256 (prefix) |
| --- | --- | ---: | ---: | --- |
| `sqrtm` | `sqrtm.rs` | 780 | 13 | `a867395cc0730e7b` |
| `logm` | `logm.rs` | 724 | 9 | `4bc0fd58f5668fc0` |
| `fractional_matrix_power` | `fractional_matrix_power.rs` | 844 | 9 | `2ca14dd14b340b13` |
| `funm` | `funm.rs` | 869 | 10 | `ea9e517df9770d7f` |
| **total** | 4 files | **3217** | **41** | |

Full sha256 values:

```text
a867395cc0730e7b6ee2557635ec52fcd282348a4a4ecc524857fadc52b484fc  rstsr-linalg-traits/tests/doc_draft/sqrtm.rs
4bc0fd58f5668fc0d1be4b2a04571ea03a4f6534df078be797db157109207d39  rstsr-linalg-traits/tests/doc_draft/logm.rs
2ca14dd14b340b131e64c5b29731f413c461364b9a4798bef393e5c6ec6ee7cb  rstsr-linalg-traits/tests/doc_draft/fractional_matrix_power.rs
ea9e517df9770d7f934ce88d89715344f5c6eef080bcdf8041f17390d5b010f7  rstsr-linalg-traits/tests/doc_draft/funm.rs
```
- Exact command (run from `/home/a/rstsr_pack/rstsr`):

```text
RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l3b --release --features faer -- --test-threads=1 --nocapture
```

- Final result: `test result: ok. 41 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (recorded runs report `finished in 0.02s`).
- Two consecutive `--nocapture` runs on the final formatted files produced **byte-identical** test stdout (the run-to-run diff is empty after removing cargo `Compiling`/`Finished`/build-script lines). The same was true before formatting; formatting only re-wrapped code, not string literals. The blocks in §2 and §6 are from the last run.
- `rustfmt --edition 2021 --check` is clean on all four files (run with the workspace `rustfmt.toml`; `max_width = 120`, `use_small_heuristics = "Max"`, `match_block_trailing_comma = true`, `wrap_comments = true`).
- The build emitted no warning from these modules; the only warning is the pre-existing build-script notice `rstsr-openblas@0.11.0-alpha.1: RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/DYLD_LIBRARY_PATH/LIBRARY_PATH/REST_EXT_DIR`, present in unrelated runs too. `--features faer` is needed only because the shared `doc_draft` harness starts with `#![cfg(feature = "faer")]`; the four families themselves run on the CPU BLAS device (`DeviceOpenBLAS`, the `DeviceBLAS` spelling in their implementations), **not** on `DeviceFaer` (§4.5).
- Devices/orders/dtypes exercised: `DeviceOpenBLAS` with default order `RowMajor`, plus explicit `ColMajor` devices (constructed with `set_default_order(ColMajor)`) for the column-major ownership and layout cases; `f64` and `num::Complex<f64>`. Other CPU-BLAS devices (MKL, BLIS, AOCL, KML, Accelerate) share the same `crates-device/rstsr-openblas/src/linalg_auto_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs` source (source inspection only; not run).
- Test conventions: mirror `schur.rs` (`num::Complex`, `rstsr::prelude::linalg::MatrixFunctionResult`, `rstsr::prelude::*`, `rstsr_core::prelude_dev::RSTSRError`, one `mod doc_<family> { use super::*; }` block per file, tests named `doc_<family>_*_openblas`, `doc_fmp_*_openblas` for `fractional_matrix_power`). `assert_allclose!` shape-checks before `rt::allclose(..., Some(tol))`; `assert_error_body!` prints and asserts the primary message with the `Error::<Variant> : ` prefix stripped (the same pattern as `schur.rs`); the arm is read with `arm_name!`, which needs the wildcard `_` required by `#[non_exhaustive]`. Exactness is pinned by `Display` string equality wherever the report calls a value exact; `Some(0.0)` alone is not treated as an exactness claim (`rt::allclose` keeps its default `atol`).
- Harness used while developing (and the exact wiring to add to `rstsr-linalg-traits/tests/doc_draft.rs`; no other harness change is needed):

```rust
// tests/tmp_l3b.rs (deleted after the run)
#![cfg(feature = "faer")]

#[path = "doc_draft/sqrtm.rs"]
mod sqrtm;
#[path = "doc_draft/logm.rs"]
mod logm;
#[path = "doc_draft/fractional_matrix_power.rs"]
mod fractional_matrix_power;
#[path = "doc_draft/funm.rs"]
mod funm;
```

For the permanent harness, add the modules in alphabetical position (the current `tests/doc_draft.rs` list is sorted by module name; the writer will also be inserting other L3 families such as `expm`, `cosm`, ...): `fractional_matrix_power`, `funm`, and `logm` go after `eigvalsh.rs` and before `inv.rs`; `sqrtm` goes after `solve_triangular.rs` and before `svd.rs`:

```rust
// between eigvalsh.rs and inv.rs
#[path = "doc_draft/fractional_matrix_power.rs"]
mod fractional_matrix_power;
#[path = "doc_draft/funm.rs"]
mod funm;
#[path = "doc_draft/logm.rs"]
mod logm;

// between solve_triangular.rs and svd.rs
#[path = "doc_draft/sqrtm.rs"]
mod sqrtm;
```

## 1. Test layout and per-family test tables

Common facts asserted in several tests (see §3 for the actual lines):

- **Branch/arm**: real input may return `Real` or `Complex` depending on the spectrum; complex input always returns `Complex`; a batch is all-or-nothing (`Complex` as soon as one slice needs it, other slices carry `im = 0` or their real part). The exact per-function rule is in §4.2.
- **Layout**: the output order follows the **device default order**: RowMajor device → `2-Dim (dyn), contiguous: Cc\nshape: [2, 2], stride: [2, 1], offset: 0` (all default-device tests); ColMajor device → `2-Dim (dyn), contiguous: Ff\nshape: [2, 2], stride: [1, 2], offset: 0` (pinned in the ColMajor case of `doc_sqrtm_conversions_openblas`); a RowMajor `[2, 2, 2]` stack → `3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0`. Source `ref_impl_matfun_stack_f` allocates outputs in device order (`stack_shape(..., order)` / `zeros_f`); an earlier probe outside the final tests showed an `.f()` input under a RowMajor device still gives `Cc` output. Left-multiplication with a column-major result in `X % X` is the order-preserving check used throughout; `allclose` shape-checks first.
- **Ownership**: inputs are never mutated (read-only, in-order `view_mut()`, owned, column-major, off-order, and error paths); outputs are always freshly allocated (`ptr !=` the input buffer). This contradicts the current module docs — see §4.1.
- **Zero-size**: no driver call; arm follows the input dtype; the empty output keeps shape (`[]` displays for a zero-size matrix; `[2, 0, 0]`, `[0, 2, 2]` shapes preserved).
- **Non-exhaustive enum**: `MatrixFunctionResult` is `#[non_exhaustive]`; external matches need `_` (E0004 without it; asserted in `doc_sqrtm_non_exhaustive_openblas`).

### 1.1 `sqrtm` (13 tests)

| Test | One-line description |
| --- | --- |
| `doc_sqrtm_real_positive_openblas` | Triangular positive-spectrum `[[4, 1], [0, 9]]`: arm `Real`, full display, shape/layout, `sqrtm(a) % sqrtm(a)` display exactly `[[ 4 1]\n [ 0 9]]`, allclose. |
| `doc_sqrtm_general_positive_openblas` | `[[2, 1], [1, 2]]` (eigenvalues 1, 3): arm `Real`, full display, `X % X` allclose. |
| `doc_sqrtm_2x2_block_openblas` | Rotation `[[0, -1], [1, 0]]`: arm `Real` (real 2x2 block handled by the real kernel; no negative real eigenvalue), display, `X % X` allclose; scaled rotation `[[0, -2], [2, 0]]` → exact `[[1, -1], [1, 1]]`, `x % x` exact `[[0, -2], [2, 0]]`. |
| `doc_sqrtm_complex_branch_openblas` | `[[-4, 0], [0, 9]]` → `Complex` display; general `[[1, 2], [3, 4]]` (negative real eigenvalue) → `Complex` display; `Z % Z` allclose. |
| `doc_sqrtm_complex_input_openblas` | Complex `[[1+1i, 0], [0, 3]]` and complex triangular `[[1+1i, 2], [0, 3-1i]]`: `Complex` displays; `Z % Z` display for the first; arms. |
| `doc_sqrtm_stack_complex_openblas` | Mixed stack (`[[4, 1], [0, 9]]`, `[[-4, 0], [0, 9]]`): whole stack `Complex`, shape `[2, 2, 2]`, 3-Dim Cc layout, full display, per-slice displays; general stack display and slices. |
| `doc_sqrtm_conversions_openblas` | `into_complex`: `Real`→`Complex` fresh buffer (`ptr !=`), same shape/layout, `im = 0`, display; ColMajor `Ff` layout survives; `into_real` on `Real` passes through same pointer; `into_real` on `Complex` → `InvalidValue`; `into_complex` on `Complex` passes through same pointer. |
| `doc_sqrtm_non_exhaustive_openblas` | Wildcard-required match on `#[non_exhaustive]` `MatrixFunctionResult` for a `Real` and a `Complex` result. |
| `doc_sqrtm_singular_openblas` | Singular PSD `[[4, 0], [0, 0]]` → `Real` `[[2, 0], [0, 0]]` (`X % X` allclose); nilpotent `[[0, 1], [0, 0]]` → `Real` `[[0, inf], [0, 0]]` (no error). |
| `doc_sqrtm_zero_size_openblas` | 1×1 `[[4]]` → `[[2]]`; real `[0, 0]` → `Real` `[]`; zero-slice batch `[2, 0, 0]` → `[]`; empty batch `[0, 2, 2]` → `[]`; complex `[0, 0]` → `Complex` `[]`. |
| `doc_sqrtm_refusals_openblas` | Non-square `[2, 3]`, 1-D, and non-square batch `[2, 2, 3]` → exact `InvalidLayout` bodies. |
| `doc_sqrtm_ownership_openblas` | Read-only `&Tensor`, in-order mutable, owned, ColMajor in-order mutable, off-order mutable under ColMajor: contents, buffer address, output freshness; error path non-square mutable unchanged. |
| `doc_sqrtm_docstring_lines_openblas` | One test pinning every line cited in `src/docs/sqrtm.md` (inputs, `sqrtm`, `x % x`, layout, arms, rotation, stack, slices, conversion, complex input, singular, 1×1, empty, errors, `into_real` error). |

### 1.2 `logm` (9 tests)

| Test | One-line description |
| --- | --- |
| `doc_logm_real_triangular_openblas` | `[[2, 1], [0, 3]]`: `Real` display, `expm(logm(a))` display, roundtrip `true`, shape/layout; `[[1, 2], [0, 3]]`: `Real` display, `expm` display, roundtrip. |
| `doc_logm_2x2_block_openblas` | Rotation `[[0, -1], [1, 0]]`: full display with `-2.220446049250313e-16` diagonal noise, `expm` display, roundtrip; scaled rotation `[[0, -2], [2, 0]]`: `Real` display (`ln 2`, `±π/2`), roundtrip. |
| `doc_logm_complex_branch_openblas` | `[[-1, 0], [0, 2]]` → `Complex` display, `expm` display; 3×3 `[[-1, 0, 0], [0, 0, -1], [0, 1, 0]]` → `Complex` arm + roundtrip; general `[[1, 2], [3, 4]]` → `Complex` arm + roundtrip. |
| `doc_logm_complex_input_openblas` | Complex diag `[[2, 0], [0, 3]]` → `Complex` display, `expm` display; complex triangular `[[1+1i, 1], [0, 1-1i]]` → display; complex `[[1+1i, 2], [0, 3-1i]]` → display; arms. |
| `doc_logm_singular_openblas` | Five singular cases (zero diag, zero on triangular diag, rank-1 general, negative eigenvalue plus zero, 1×1 zero): all `InvalidValue` with the exact body; mutable error path unchanged and same address. |
| `doc_logm_zero_size_openblas` | 1×1 `[[2]]` → `[[0.693...]]`; 1×1 `[[1]]` → `[[0]]`; real `[0, 0]` → `Real` `[]`; `[2, 0, 0]`; `[0, 2, 2]`; complex `[0, 0]` → `Complex` `[]`. |
| `doc_logm_refusals_openblas` | `[2, 3]`, 1-D, `[2, 2, 3]` → exact `InvalidLayout` bodies. |
| `doc_logm_ownership_openblas` | Read-only, in-order mutable, owned, ColMajor in-order mutable, off-order mutable: unchanged, same/fresh pointers, roundtrip; singular mutable error path unchanged/same address. |
| `doc_logm_docstring_lines_openblas` | One test pinning every line cited in `src/docs/logm.md` (a, logm, expm, roundtrip, layout, arm, diag, rotation, scaled rotation, negative eigenvalue, complex diag, complex triangular, stack, slices, 1×1, empty, ownership, errors). |

### 1.3 `fractional_matrix_power` (9 tests; test names use `doc_fmp_*`)

| Test | One-line description |
| --- | --- |
| `doc_fmp_integer_openblas` | Integer `p` dispatches to `matrix_power`: `p=2` on `[[1, 2], [3, 4]]` → `Real` `[[7, 10], [15, 22]]` (= `matrix_power`) with shape/layout; `p=-1` on `[[2, 1], [0, 3]]` → display and `b % b^-1` = `I`; `p=2`/`p=0` displays; diag `p=-1` → `[[ 0.5 -0]\n [ 0 0.25]]`; `p=2` on `[[-4, 0], [0, 9]]` → `Real` `[[16, 0], [0, 81]]` (arm preserved). |
| `doc_fmp_fractional_openblas` | `p=0.5`: triangular `[[4, 1], [0, 9]]` noisy display and noisy `x % x` display (allclose `true`); diagonal exact `[[2, 0], [0, 3]]` and exact `x % x`; `[[2, 1], [1, 2]]` display + allclose; diag `p=-0.5`; singular `[[4, 0], [0, 0]]` `p=0.5` → `Real` `[[2, 0], [0, 0]]` (`funm` fallback); arms. |
| `doc_fmp_complex_branch_openblas` | `[[-4, 0], [0, 9]]` `p=0.5` → `Complex` display + `Z % Z` allclose; `[[1, 2], [3, 4]]` `p=0.5` → `Complex` display; rotation `p=0.5` → `Complex` arm even though values are real to rounding, display, `Z % Z` allclose. |
| `doc_fmp_complex_input_openblas` | Complex `[[4, 1], [0, 9]]` `p=0.5` → `Complex` display; complex `[[1+1i, 2], [0, 3-1i]]` `p=2.0` → `Complex` display (= `matrix_power`). |
| `doc_fmp_errors_openblas` | Singular `p=-0.5` (two matrices) → fmp `InvalidValue` body; singular `p=-2.0` → `Lapack GETRF (info = 2)`; `p=NaN` → not finite; `p=±INFINITY` → not a finite integer. |
| `doc_fmp_zero_size_openblas` | 1×1 `[[4]]`: `p=0.5` → `[[2]]`, `p=2` → `[[16]]`; real `[0, 0]` both `p` → `Real` `[]`; `[2, 0, 0]`; `[0, 2, 2]`; complex `[0, 0]` both `p` → `Complex` `[]`. |
| `doc_fmp_refusals_openblas` | Non-square `[2, 3]`: fractional `p=0.5` → fmp body, integer `p=2` → `matrix_power` body; 1-D both `p` → layout body; batch `[2, 2, 3]` `p=0.5` → fmp body. |
| `doc_fmp_ownership_openblas` | Fractional path: read-only, in-order mutable, owned, ColMajor in-order mutable unchanged/same-address/fresh; integer path: read-only, mutable, owned; error paths (non-square mutable, singular negative mutable) unchanged/same address. |
| `doc_fmp_docstring_lines_openblas` | One test pinning every line cited in `src/docs/fractional_matrix_power.md` (integer and fractional displays, `x % x`, layouts, arms, singular fallback, complex branch, rotation, complex input, stack, 1×1, empty, ownership, errors). |

### 1.4 `funm` (10 tests)

| Test | One-line description |
| --- | --- |
| `doc_funm_exp_real_openblas` | `exp` on real diag `[[1, 0], [0, 2]]` → `Real` display, shape/layout, `expm` same display, allclose line; `exp` on `[[1, 2], [0, 3]]` → display, `expm` display, allclose `true`; `exp` on `[[1, 2], [3, 4]]` → display, `expm` display, allclose `true`. |
| `doc_funm_genuinely_complex_openblas` | `ln` on `[[-1, 0], [0, 4]]` → `Complex` display; `ln` on `[[1, 2], [3, 4]]` → `Complex` display; `cis` (`cos x + i sin x`) on `[[1, 0], [0, 2]]` → `Complex` display; `cis` on zero → `Real` `[[1, 0], [0, 1]]`; arms. |
| `doc_funm_defective_openblas` | SciPy's defective `[[1, 1], [0, 1]]` with `exp`: `Real` result `[[e, 0], [0, e]]` (matches `[[e, 0], [0, e]]`, does not match exact `[[e, e], [0, e]]`), `funm(a) % funm(a)` display, `expm` display `[[e, e], [0, e]]` (1 ulp), `funm` vs `expm` allclose `false` (tol 1e-6). |
| `doc_funm_complex_openblas` | Complex `[[1+1i, 2], [0, 3-1i]]` `exp` → `Complex` display, `expm` display, allclose `true`; `z^2` → `Complex` display equal to `matrix_power(a, 2)`; complex real-valued diag `exp` → `Complex` display. |
| `doc_funm_stack_openblas` | Mixed stack with `ln` → whole stack `Complex`, shape `[2, 2, 2]`, 3-Dim Cc layout, full display, per-slice displays; real stack with `exp` → `Real` display; complex stack with `exp` → `Complex` display. |
| `doc_funm_closure_capture_openblas` | `move`-capturing scaled closure (`2 * z`) → `Real` `[[2, 0], [0, 4]]`; `z^2` on `[[1, 2], [0, 3]]` → `Real` `[[1, 8], [0, 9]]` (= `matrix_power`); `z^2` on `[[1, 2], [3, 4]]` → `Real` noisy display. |
| `doc_funm_zero_size_openblas` | 1×1 `[[1]]` `exp`; 1×1 `[[-1]]` `ln` → `Complex`; 1×1 `[[0]]` `ln` → `Real` `[[-inf]]` (no error); real `[0, 0]` → `Real` `[]`; `[2, 0, 0]`; `[0, 2, 2]`; complex `[0, 0]` → `Complex` `[]`. |
| `doc_funm_refusals_openblas` | `[2, 3]`, 1-D, `[2, 2, 3]` → exact `InvalidLayout` bodies. |
| `doc_funm_ownership_openblas` | Read-only, in-order mutable, owned, ColMajor in-order mutable unchanged/same-address/fresh; non-square mutable error path unchanged. |
| `doc_funm_docstring_lines_openblas` | One test pinning every line cited in `src/docs/funm.md` (exp, expm comparisons, z², defective, ln, cis, complex input, stack, 1×1, empty, ownership, errors). |

## 2. Docstring-ready output blocks (verbatim; all asserted)

These are the complete `println!` outputs of the four `doc_*_docstring_lines_openblas` tests, in the order they print. Every block is also copied with its surrounding context in §6. A test's own name is not part of the block (the harness prints it). Use these lines when authoring `src/docs/sqrtm.md`, `src/docs/logm.md`, `src/docs/fractional_matrix_power.md`, `src/docs/funm.md`, and the `MatrixFunctionResult` docstring region (`src/traits_def.rs`). Each formatted line is compared to the literal in the source, so a single changed digit fails the test.

### `sqrtm` — `doc_sqrtm_docstring_lines_openblas`

```text
a:
[[ 4 1]
 [ 0 9]]
sqrtm(a):
[[ 2 0.2]
 [ 0 3]]
sqrtm(a) % sqrtm(a):
[[ 4 1]
 [ 0 9]]
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
arm: Real
sqrtm([[-4, 0], [0, 9]]):
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
arm: Complex
sqrtm([[0, -2], [2, 0]]):
[[ 1 -1]
 [ 1 1]]
arm: Real
x % x:
[[ 0 -2]
 [ 2 0]]
sqrtm(stack):
[[[ 2+0i 0.2+0i]
  [ 0+0i 3+0i]]

 [[ 0+2i 0+0i]
  [ 0+0i 3+0i]]]
slice 0:
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
slice 1:
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
into_complex():
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
into_complex() layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
sqrtm([[1+1i, 0], [0, 3]]):
[[ 1.0986841134678098+0.45508986056222733i 0+0i]
 [ 0+0i 1.7320508075688772+0i]]
sqrtm([[4, 0], [0, 0]]):
[[ 2 0]
 [ 0 0]]
sqrtm([[0, 1], [0, 0]]):
[[ 0 inf]
 [ 0 0]]
sqrtm([[4]]):
[[ 2]]
sqrtm([[]]): shape [0, 0], value:
[]
sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"the matrix function is complex for this input; no real form exists\"" = "the matrix function is complex for this input; no real form exists"
```

### `logm` — `doc_logm_docstring_lines_openblas`

```text
a:
[[ 2 1]
 [ 0 3]]
logm(a):
[[ 0.6931471805599453 0.4054651081081643]
 [ 0 1.0986122886681098]]
arm: Real
expm(logm(a)):
[[ 2 0.9999999999999997]
 [ 0 3.000000000000001]]
expm(logm(a)) allclose a: true
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
logm([[1, 0], [0, 2]]):
[[ 0 0]
 [ 0 0.6931471805599453]]
logm([[0, -1], [1, 0]]):
[[ -0.0000000000000002220446049250313 -1.5707963267948963]
 [ 1.5707963267948963 -0.0000000000000002220446049250313]]
rotation arm: Real
logm([[0, -2], [2, 0]]):
[[ 0.693147180559945 -1.5707963267948963]
 [ 1.5707963267948963 0.693147180559945]]
logm([[-1, 0], [0, 2]]):
[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
 [ 0+0i 0.6931471805599442+0i]]
arm: Complex
logm([[2+0i, 0+0i], [0+0i, 3+0i]]):
[[ 0.6931471805599453+0i 0+0i]
 [ 0+0i 1.0986122886681098+0i]]
logm([[1+1i, 1], [0, 1-1i]]):
[[ 0.3465735902799727+0.7853981633974483i 0.7853981633974483+0i]
 [ 0+0i 0.3465735902799727-0.7853981633974483i]]
stack arm: Complex
logm(stack):
[[[ 0+0i 1.0986122886681096+0i]
  [ 0+0i 1.0986122886681098+0i]]

 [[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
  [ 0+0i 0.6931471805599442+0i]]]
slice 0:
[[ 0+0i 1.0986122886681096+0i]
 [ 0+0i 1.0986122886681098+0i]]
slice 1:
[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
 [ 0+0i 0.6931471805599442+0i]]
logm([[2]]):
[[ 0.6931471805599453]]
logm([[]]): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable input same address: true
logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
```

### `fmp` — `doc_fmp_docstring_lines_openblas`

```text
fractional_matrix_power((a, 2.0)):
[[ 7 10]
 [ 15 22]]
arm: Real
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
fractional_matrix_power((b, -1.0)):
[[ 0.5 -0.16666666666666666]
 [ 0 0.3333333333333333]]
b % b^-1:
[[ 1 0]
 [ 0 1]]
fractional_matrix_power((b, 2.0)):
[[ 4 5]
 [ 0 9]]
fractional_matrix_power((diag(2, 4), -1.0)):
[[ 0.5 -0]
 [ 0 0.25]]
fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):
[[ 16 0]
 [ 0 81]]
integer p arm: Real
fractional_matrix_power((diag(4, 9), 0.5)):
[[ 2 0]
 [ 0 3]]
x % x:
[[ 4 0]
 [ 0 9]]
fractional_matrix_power((diag(4, 9), -0.5)):
[[ 0.5 0]
 [ 0 0.3333333333333333]]
fractional_matrix_power(([[4, 1], [0, 9]], 0.5)):
[[ 1.9999999999999964 0.20000000000000004]
 [ 0 3.000000000000005]]
x % x:
[[ 3.999999999999986 1.0000000000000004]
 [ 0 9.00000000000003]]
x % x allclose a: true
fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):
[[ 1.3660254037844384 0.3660254037844386]
 [ 0.3660254037844386 1.3660254037844384]]
fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):
[[ 2 0]
 [ 0 0]]
singular p > 0 arm: Real
fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):
[[ 0.00000000000000012246467991473532+2i 0+0i]
 [ 0+0i 3+0i]]
fractional p arm: Complex
fractional_matrix_power((rotation, 0.5)):
[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]
 [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]
rotation arm: Complex
fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
stack arm: Complex
fractional_matrix_power((stack, 0.5)):
[[[ 1.9999999999999964+0i 0.20000000000000004+0i]
  [ 0+0i 3.000000000000005+0i]]

 [[ 0.00000000000000012246467991473532+2i 0+0i]
  [ 0+0i 3+0i]]]
slice 0:
[[ 1.9999999999999964+0i 0.20000000000000004+0i]
 [ 0+0i 3.000000000000005+0i]]
slice 1:
[[ 0.00000000000000012246467991473532+2i 0+0i]
 [ 0+0i 3+0i]]
fractional_matrix_power(([[4]], 0.5)):
[[ 2]]
fractional_matrix_power(([[4]], 2.0)):
[[ 16]]
fractional_matrix_power([[]], 0.5): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable input same address: true
fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"
"\"fractional_matrix_power: the power is not finite\"" = "fractional_matrix_power: the power is not finite"
"\"fractional_matrix_power: the power is not a finite integer\"" = "fractional_matrix_power: the power is not a finite integer"
```

### `funm` — `doc_funm_docstring_lines_openblas`

```text
funm(([[1, 0], [0, 2]], exp)):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
arm: Real
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
funm(([[1, 2], [0, 3]], exp)):
[[ 2.718281828459045 17.367255094728623]
 [ 0 20.085536923187668]]
expm([[1, 2], [0, 3]]):
[[ 2.7182818284590455 17.367255094728648]
 [ 0 20.08553692318771]]
funm vs expm allclose (tol 1e-12): true
funm(([[1, 2], [3, 4]], exp)):
[[ 51.96895619870501 74.73656456700321]
 [ 112.10484685050483 164.07380304920983]]
expm([[1, 2], [3, 4]]):
[[ 51.96895619870506 74.73656456700327]
 [ 112.10484685050493 164.07380304920994]]
funm vs expm allclose (tol 1e-12): true
funm(([[1, 2], [0, 3]], z^2)):
[[ 1 8]
 [ 0 9]]
arm: Real
funm(([[1, 1], [0, 1]], exp)):
[[ 2.718281828459045 0]
 [ 0 2.718281828459045]]
arm: Real
matches [[e, 0], [0, e]]: true
funm(a) % funm(a):
[[ 7.3890560989306495 0]
 [ 0 7.3890560989306495]]
expm([[1, 1], [0, 1]]):
[[ 2.7182818284590455 2.718281828459045]
 [ 0 2.7182818284590455]]
funm vs expm allclose (tol 1e-6): false
funm(([[-1, 0], [0, 4]], ln)):
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
arm: Complex
funm(([[1, 0], [0, 2]], cis)):
[[ 0.5403023058681398+0.8414709848078965i 0+0i]
 [ 0+0i -0.4161468365471424+0.9092974268256817i]]
funm(([[0, 0], [0, 0]], cis)):
[[ 1 0]
 [ 0 1]]
arm: Real
funm((complex [[1+1i, 2], [0, 3-1i]], exp)):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305506-4.902591924023433i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
arm: Complex
expm(complex a):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305504-4.902591924023432i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
funm vs expm allclose (tol 1e-12): true
stack arm: Complex
funm((stack, ln)):
[[[ 0+0i 1.0986122886681098+0i]
  [ 0+0i 1.0986122886681098+0i]]

 [[ 0+3.141592653589793i 0+0i]
  [ 0+0i 1.3862943611198906+0i]]]
slice 0:
[[ 0+0i 1.0986122886681098+0i]
 [ 0+0i 1.0986122886681098+0i]]
slice 1:
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
funm((stack, exp)):
[[[ 2.718281828459045 17.367255094728623]
  [ 0 20.085536923187668]]

 [[ 2.718281828459045 0]
  [ 0 7.38905609893065]]]
arm: Real
funm(([[1]], exp)):
[[ 2.718281828459045]]
funm(([[-1]], ln)):
[[ 0+3.141592653589793i]]
funm(([[0]], ln)):
[[ -inf]]
ln([[0]]) arm: Real
funm([[]], exp): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 1 2]
 [ 3 4]]
mutable input unchanged: true
mutable input same address: true
funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
```


## 3. Supporting asserted facts

All lines below are printed and asserted in the named tests (the full per-test output is in §6). They are grouped by the fact they establish.

### 3.1 Arm rules (`Real` vs `Complex`), by case

| Case | `sqrtm` | `logm` | `fractional_matrix_power` | `funm` |
| --- | --- | --- | --- | --- |
| real pos. triangular `[[4, 1], [0, 9]]` | `Real` | n/a | `Real` for `p=0.5`; `Real` for integer `p` | n/a |
| real pos. triangular `[[2, 1], [0, 3]]` | n/a | `Real` | n/a (`p=2` → `Real`; `p=-1` → `Real`) | `exp` → `Real` |
| real `[[2, 1], [1, 2]]` | `Real` | n/a | `p=0.5` → `Real` | n/a |
| rotation `[[0, -1], [1, 0]]` (2×2 block, eigenvalues `±i`) | `Real` (real kernel handles the block) | `Real` (complex kernel then `_maybe_real`) | `p=0.5` → `Complex` (no `_maybe_real` in the complex branch) | n/a |
| scaled rotation `[[0, -2], [2, 0]]` | `Real`, exact `[[1, -1], [1, 1]]` | `Real` (`[[ln 2, -π/2], [π/2, ln 2]]` to rounding) | n/a | n/a |
| real `[[-4, 0], [0, 9]]` (negative real eigenvalue) | `Complex` | n/a | integer `p=2` → `Real` `[[16, 0], [0, 81]]`; `p=0.5` → `Complex` | n/a |
| real `[[-1, 0], [0, 2]]` | n/a | `Complex` | n/a | n/a |
| real `[[-1, 0], [0, 4]]` | n/a | n/a | n/a | `ln` → `Complex` |
| real `[[1, 0], [0, 2]]` | n/a | `Real` | n/a | `exp` → `Real`; `cis` → `Complex` |
| real `[[1, 2], [3, 4]]` (negative eigenvalue ≈ -0.372) | `Complex` | `Complex` | `p=0.5` → `Complex`; `p=2` → `Real` (see `doc_fmp_integer` for `[[1, 2], [3, 4]]`) | `exp` → `Real`; `ln` → `Complex`; `z^2` → `Real` |
| singular real `[[4, 0], [0, 0]]` | `Real` `[[2, 0], [0, 0]]` | `InvalidValue` (no log) | `p=0.5` → `Real` `[[2, 0], [0, 0]]` (`funm` fallback); `p=-0.5` → `InvalidValue` | n/a |
| real zero matrix `[[0, 0], [0, 0]]` | n/a | n/a | n/a | `cis` → `Real` `[[1, 0], [0, 1]]` |
| real `[[0, 1], [0, 0]]` (nilpotent) | `Real` `[[0, inf], [0, 0]]` | `InvalidValue` | n/a | n/a |
| complex input (any case tested) | `Complex` | `Complex` | `Complex` (integer or fractional `p`) | `Complex` |
| mixed stack | `Complex` for all slices (`im = 0` in the real slice) | `Complex` for all slices | `Complex` for all slices | `Complex` for all slices with `ln`; `Real` for an all-real `exp` stack; `Complex` for a complex dtype stack |
| 1×1 `[[0]]` | n/a | `InvalidValue` | n/a | `ln` → `Real` `[[-inf]]` (no error) |

Evidence lines (all from §6):

- `sqrtm` rotation arm: `doc_sqrtm_2x2_block_openblas` prints `rotation arm: Real`; `doc_sqrtm_complex_branch_openblas` prints `arm: Complex` for `[[-4, 0], [0, 9]]`; `doc_sqrtm_conversions_openblas` prints `into_real() on Real:...` and the error for the `Complex` arm.
- `logm` rotation: `doc_logm_2x2_block_openblas` prints `rotation arm: Real` with the `-2.220446049250313e-16` diagonal and `round-trip ... allclose ...: true`; `doc_logm_complex_branch_openblas` prints `arm: Complex` for `[[-1, 0], [0, 2]]`.
- `fmp`: `doc_fmp_integer_openblas` prints `p = 2.0 on [[-4, 0], [0, 9]] arm: Real`; `doc_fmp_complex_branch_openblas` prints `rotation arm: Complex`; `doc_fmp_docstring_lines_openblas` prints `integer p arm: Real` and `fractional p arm: Complex` for the same `[[-4, 0], [0, 9]]` matrix.
- `funm`: `doc_funm_genuinely_complex_openblas` prints `cis on zero matrix arm: Real`; `doc_funm_complex_openblas` prints `complex real-valued arm: Complex`; `doc_funm_zero_size_openblas` prints `ln([[0]]) arm: Real`.
- Batch: `doc_sqrtm_stack_complex_openblas` prints `arm: Complex`; `doc_logm_docstring_lines_openblas` prints `stack arm: Complex`; `doc_fmp_docstring_lines_openblas` prints `stack arm: Complex`; `doc_funm_stack_openblas` prints `ln stack arm: Complex`, `exp stack arm: Real`, `complex stack arm: Complex`.

### 3.2 Error catalog (variant and exact asserted body)

`assert_error_body!` splits the `Error::<Variant> : ` prefix off and asserts the remainder; the lines below are the exact remainders printed by the tests. Note the recurring literal-message quirk (§4.7): five errors carry `"\"<text>\"" = "<text>"` as the body; it is what the current implementation produces and is asserted as such, not normalized.

| Trigger | Variant | Exact asserted body (as printed) | Test |
| --- | --- | --- | --- |
| `sqrtm`, `logm`, `funm`, `fractional_matrix_power` (`p=0.5` or `p=2`) on 1-D input | `InvalidLayout` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` | refusals tests (all four; fmp twice) |
| `sqrtm` on `[2, 3]` or `[2, 2, 3]` batch | `InvalidLayout` | `sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` | `doc_sqrtm_refusals_openblas` |
| `logm` on `[2, 3]` or batch | `InvalidLayout` | `logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` | `doc_logm_refusals_openblas` |
| `funm` on `[2, 3]` or batch | `InvalidLayout` | `funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` | `doc_funm_refusals_openblas` |
| `fractional_matrix_power` `p=0.5` on `[2, 3]` or batch | `InvalidLayout` | `fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` | `doc_fmp_refusals_openblas` |
| `fractional_matrix_power` integer `p=2.0` on `[2, 3]` | `InvalidLayout` | `matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3` | `doc_fmp_refusals_openblas` |
| `sqrtm` `into_real()` on a `Complex` arm | `InvalidValue` | `"\"the matrix function is complex for this input; no real form exists\"" = "the matrix function is complex for this input; no real form exists"` | `doc_sqrtm_conversions_openblas`, `doc_sqrtm_docstring_lines_openblas` |
| `logm` on singular matrices (five cases: zero diag, triangular zero diag, rank-1, negative eig + zero, 1×1 zero) | `InvalidValue` | `"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"` | `doc_logm_singular_openblas`, `doc_logm_ownership_openblas`, `doc_logm_docstring_lines_openblas` |
| `fractional_matrix_power` `p=-0.5` on singular `[[1,0],[0,0]]` or `[[1,2],[0,0]]` | `InvalidValue` | `"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"` | `doc_fmp_errors_openblas`, `doc_fmp_ownership_openblas`, `doc_fmp_docstring_lines_openblas` |
| `fractional_matrix_power` integer `p=-2.0` on singular `[[1,0],[0,0]]` | `InvalidValue` | `Lapack GETRF (info = 2)` (no quirk; driver message) | `doc_fmp_errors_openblas` |
| `fractional_matrix_power` `p=NaN` | `InvalidValue` | `"\"fractional_matrix_power: the power is not finite\"" = "fractional_matrix_power: the power is not finite"` | `doc_fmp_errors_openblas` |
| `fractional_matrix_power` `p=INFINITY` or `NEG_INFINITY` | `InvalidValue` | `"\"fractional_matrix_power: the power is not a finite integer\"" = "fractional_matrix_power: the power is not a finite integer"` | `doc_fmp_errors_openblas` |

No numerical-domain error was found for `sqrtm` or `funm`: `sqrtm` returns `[[0, inf], [0, 0]]` for the nilpotent matrix and `[[2, 0], [0, 0]]` for the singular PSD matrix; `funm` returns `[[-inf]]` for `ln([[0]])`. `funm` and `sqrtm` only error on layout in the cases tested. `funm` was not tested on a matrix where the closure returns NaN/Inf (e.g. `ln` of a matrix with a zero eigenvalue larger than 1×1); only the 1×1 `[[0]]` case was pinned.

### 3.3 Ownership, scratch and pointer facts (contradicts module docs)

All four families, for read-only `&Tensor`, in-order `m.view_mut()` (RowMajor `.c()` under default device; ColMajor `.f()` under a ColMajor device), off-order mutable view, and owned `Tensor`:

- the caller's input buffer is **unchanged** (asserted with `rt::allclose(..., Some(0.0))`; exact content also pinned by `Display` for the mutable cases where a non-trivial matrix was used);
- for an in-order mutable view, the input pointer is the same before and after the call (`ptr ==`) and the output pointer is different (`ptr !=`);
- for an owned input, the output pointer is different from the input's old pointer (`ptr !=`);
- for an off-order mutable view under a ColMajor device, the input is unchanged and the output is fresh;
- **error paths** also leave a mutable input untouched (`ptr ==`, contents equal): `sqrtm`/`funm`/`fmp` on a non-square mutable view, `logm` on a singular mutable view, `fmp` on a singular matrix with `p=-0.5`;
- the `into_complex`/`into_real` pointer facts in `doc_sqrtm_conversions_openblas` (see §3.5).

Source corroboration: `ref_impl_matfun_stack_f` (`rstsr-linalg-traits/src/ref_impl_blas.rs`) calls `overwritable_convert_with_order(a, order)` and then only uses `converted.view()`: the Schur preparation receives `slice.view()` and the per-slice runner receives `a_orig.view()`. The `?GEES` bridge therefore writes into its own column-major copy, not into the caller's buffer. The `// the owned row never mutates a` comment in all four `blas_impl` wrappers agrees with the tests; the module-doc sentence "The input is consumed as scratch on the Schur path (`?GEES` overwrites an in-order owned or mutable input)" does not.

### 3.4 Zero-size and layout facts

- Zero-size matrix axes (`[0, 0]`), non-empty batches of zero-size slices (`[2, 0, 0]`), and empty batches of 2×2 slices (`[0, 2, 2]`): all return `Ok` with the same shape string (`[0, 0]`, `[2, 0, 0]`, `[0, 2, 2]`) and `[]` display; no driver call is observable. The arm follows the input dtype for all four (`Real` for real, `Complex` for complex).
- 1×1: `sqrtm([[4]]) = [[2]]`; `logm([[2]]) = [[0.6931471805599453]]`, `logm([[1]]) = [[0]]`; `fmp([[4]], 0.5) = [[2]]`, `fmp([[4]], 2.0) = [[16]]`; `funm([[1]], exp) = [[2.718281828459045]]`, `funm([[-1]], ln) = [[0+3.141592653589793i]]`, `funm([[0]], ln) = [[-inf]]`.
- Output layout follows the **device default order**: a ColMajor device with an in-order `.f()` input gives `Ff` (`doc_sqrtm_conversions_openblas`), while a default RowMajor device gives `Cc` in every test; `into_complex` keeps the result layout (`Cc` or `Ff`). A RowMajor `[2, 2, 2]` stack is `3-Dim (dyn), contiguous: Cc\nshape: [2, 2, 2], stride: [4, 2, 1], offset: 0`. The stronger statement that the input order is ignored (e.g. `.f()` input under RowMajor still returns `Cc`, `.c()` input under ColMajor returns `Ff`) was observed in an earlier probe outside the final tests and follows from `ref_impl_matfun_stack_f`, which allocates outputs in device order; the final tests pin only the `Ff` case for `.f()` under ColMajor and `Cc` everywhere under RowMajor.
- Complex display format: `a+bi` (e.g. `0+0i`, `3+0i`); `-0` prints as `-0`; `inf` prints as `inf`; negative zero in a real inverse is pinned in `fmp((diag(2,4), -1.0))` → `[[ 0.5 -0]\n [ 0 0.25]]`.

### 3.5 Conversion facts (`MatrixFunctionResult::into_complex` / `into_real`)

`doc_sqrtm_conversions_openblas` (the impl is on the enum and is generic, so the same applies to the other three families' results):

- `into_complex()` on a `Real` arm: fresh complex buffer (`ptr !=`), same shape and same layout (`Cc`, and `Ff` under ColMajor), entries `im = 0`, display `[[ 2+0i 0.2+0i]\n [ 0+0i 3+0i]]`.
- `into_complex()` on a `Complex` arm: pass-through, same buffer (`ptr ==`), display unchanged.
- `into_real()` on a `Real` arm: pass-through, same buffer (`ptr ==`), display unchanged.
- `into_real()` on a `Complex` arm: `InvalidValue` error (body in §3.2).
- **For a complex-input result, neither method exists** (`into_complex`/`into_real` only resolve for `MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T>, B, D>>` with `T: Float`; a complex-input result is `MatrixFunctionResult<Tensor<Complex<f64>, B, D>, Tensor<Complex<f64>, B, D>>`). See §4.3 for the compile evidence and the module-doc statements this contradicts.
- `MatrixFunctionResult` is `#[non_exhaustive]`: external matches must include `_`; without it, E0004 ("non-exhaustive patterns: `_` not covered"). Asserted by `doc_sqrtm_non_exhaustive_openblas`.

### 3.6 `funm` and `logm` cross-checks (differences worth not mixing)

- `funm` with `exp` matches `expm` on the tested real matrices (displays differ in the last few digits, and both displays are pinned separately): e.g. `funm(([[1, 2], [0, 3]], exp))` prints `[[ 2.718281828459045 17.367255094728623]\n [ 0 20.085536923187668]]` while `expm([[1, 2], [0, 3]])` prints `[[ 2.7182818284590455 17.367255094728648]\n [ 0 20.08553692318771]]`; allclose at 1e-12 is `true`.
- `logm` and `funm` use different algorithms, so their values differ in the last bit on the same triangular input: `logm([[1, 2], [0, 3]])` prints the `(0, 1)` entry as `1.0986122886681096`, while `funm((stack, ln))` slice 0 (the same matrix inside a stack) prints `1.0986122886681098` in both the diagonal and off-diagonal entries. Both are pinned by their own tests; do not move a value from one family's block to the other's docstring.
- `logm` on real `[[1, 2], [0, 3]]` and `funm` on the same input don't have a shared doc example; keep them separate.
- `expm` itself is documented by the `expm` worker (L3-DOCODE-A); this report pins `expm` outputs only as cross-check lines inside `logm`/`funm` tests.

### 3.7 `fractional_matrix_power` numeric details (avoid clean-looking wrong lines)

- Integer `p`: the result equals `matrix_power`; `p=2.0` on `[[1, 2], [3, 4]]` → `[[ 7 10]\n [ 15 22]]`; `p=-1.0` on `[[2, 1], [0, 3]]` → `[[ 0.5 -0.16666666666666666]\n [ 0 0.3333333333333333]]` with `b % b^-1 = [[1, 0], [0, 1]]`; `p=2.0` on `[[2, 1], [0, 3]]` → `[[ 4 5]\n [ 0 9]]`; `p=0.0` → `[[ 1 0]\n [ 0 1]]`; `p=-1.0` on `diag(2, 4)` → `[[ 0.5 -0]\n [ 0 0.25]]` (the `-0` is real and pinned); `p=2.0` on `[[-4, 0], [0, 9]]` → `[[ 16 0]\n [ 0 81]]` (arm `Real`).
- Fractional `p=0.5` on a non-diagonal triangular matrix carries last-bit noise: `[[4, 1], [0, 9]]` → `[[ 1.9999999999999964 0.20000000000000004]\n [ 0 3.000000000000005]]`, and `x % x` → `[[ 3.999999999999986 1.0000000000000004]\n [ 0 9.00000000000003]]` (allclose `true` at 1e-12). Use the diagonal `[[4, 0], [0, 9]]` for the clean example (`[[ 2 0]\n [ 0 3]]`, `x % x` = `[[ 4 0]\n [ 0 9]]`); for the noisy example, paste the exact digits above.
- `p=0.5` on `[[2, 1], [1, 2]]` → `[[ 1.3660254037844384 0.3660254037844386]\n [ 0.3660254037844386 1.3660254037844384]]`; `x % x` allclose `true`.
- `p=-0.5` on `diag(4, 9)` → `[[ 0.5 0]\n [ 0 0.3333333333333333]]`.
- Singular `[[4, 0], [0, 0]]` with `p=0.5`: `funm` fallback path → `Real` `[[ 2 0]\n [ 0 0]]` (`x % x` allclose `[[4, 0], [0, 0]]`); the same matrix with `p=-0.5` errors (§3.2). Integer `p=2.0` on that matrix was not pinned in the final tests (§4.12).
- Rotation `[[0, -1], [1, 0]]` with `p=0.5`: the result is the real 45° rotation to rounding, but the arm is `Complex`: `[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]\n [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]`; `Z % Z` allclose `a` at 1e-12.
- Complex input: `[[4, 1], [0, 9]]` with `p=0.5` → `[[ 1.9999999999999964+0i 0.20000000000000004+0i]\n [ 0+0i 3.000000000000005+0i]]`; complex `[[1+1i, 2], [0, 3-1i]]` with `p=2.0` → `[[ 0+2i 8+0i]\n [ 0+0i 8-6i]]`.

## 4. Surprises, cautions and doc discrepancies for the writer

These are the points where the current source comments/docs (`src/traits_def.rs`, `src/blas_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs`) disagree with observed behavior or omit something the writer is likely to document. The tests are the evidence; decide the prose, then keep it consistent with §2/§3.

### 4.1 Input is only read, never consumed as scratch

Current module docs (all four) say: "The input is consumed as scratch on the Schur path (`?GEES` overwrites an in-order owned or mutable input); the outputs are fresh." **Observed:** the input is never modified — read-only, in-order mutable (`view_mut()`), owned `Tensor`, ColMajor in-order, off-order mutable, and error paths all leave the input bit-for-bit unchanged and keep the same address for mutable views; every output is a fresh allocation. The `// the owned row never mutates a` comment in all four `blas_impl` wrappers is correct. The source only passes `converted.view()` into the Schur preparation and the runner, so `?GEES` works on an internal column-major copy. Suggested wording: "The input is only read (passing an owned `Tensor` or a mutable view does not modify it); the outputs are freshly allocated. Zero-size slices return empty outputs without a driver call." Do not repeat the "consumed as scratch" claim.

### 4.2 The real-vs-complex arm rule in the `MatrixFunctionResult` docstring is not accurate as written

Current `src/traits_def.rs` text: "no negative real eigenvalue for `sqrtm`; no negative real eigenvalue and no 2x2 block for `logm` and `fractional_matrix_power`; an everywhere-negligible imaginary part for `funm`". Observed:

- `sqrtm`: `Real` iff no negative real eigenvalue; a real 2×2 block is handled by the real kernel (rotation `[[0, -1], [1, 0]]` → `Real`; scaled rotation → exact `[[1, -1], [1, 1]]`). Matches the "no negative real eigenvalue" part.
- `logm`: the **kernel** choice is "no negative real eigenvalue and no 2×2 block"; but the **arm** is decided after the complex kernel by `_maybe_real`. A rotation (2×2 block, no negative real eigenvalue) runs the complex kernel and comes back `Real` (with `-2.22e-16` diagonal noise); a negative real eigenvalue gives `Complex`. So a 2×2 block alone does not force `Complex` for `logm`; the current sentence is wrong at the arm level (it is right for the kernel level). In every tested case, a real input returns `Real` when there is no negative real eigenvalue, and `Complex` when there is one; the code takes the real kernel when there is no 2×2 block, and otherwise the complex kernel followed by `_maybe_real`.
- `fractional_matrix_power`: an **integer** `p` dispatches to `matrix_power`, which preserves the dtype and therefore the arm: `p=2.0` on `[[-4, 0], [0, 9]]` → `Real` `[[16, 0], [0, 81]]`, and `p=2.0` on `[[1, 2], [3, 4]]` → `Real`; fractional `p` follows the stated rule (no negative real eigenvalue, no 2×2 block; otherwise `Complex`, with no `_maybe_real`), so a rotation with `p=0.5` is `Complex` even though the values are real to rounding. For singular matrices with `p > 0` the `funm` fallback runs and may still produce `Real` (e.g. `[[4, 0], [0, 0]]`, `p=0.5` → `Real`). The current sentence is correct for fractional `p` but needs the integer-`p` dispatch spelled out.
- `funm`: `Real` iff the imaginary part is everywhere negligible (`_maybe_real`): `exp` of real matrices → `Real`, `cis` on the zero matrix → `Real`, `cis` on `[[1, 0], [0, 2]]` → `Complex`, `ln` with a negative eigenvalue → `Complex`. Matches the current sentence.
- Complex input: `Complex` for all four, even when the values are real (complex `diag(1, 2)` `exp` → `Complex`; complex `[[1+1i, 2], [0, 3-1i]]` with integer `p=2` → `Complex`).
- Stack: the variant is batch-wide; one complex slice makes the whole stack `Complex`; the other slices carry `im = 0` (or their real part for `funm`). Matches the current sentence.

Suggested replacement for the sentence, if the writer wants one rule:

```text
A real input returns `Real` when the matrix function has a real value and the
implementation takes the real branch: for `sqrtm` when there is no negative
real eigenvalue (a 2x2 real Schur block is handled by the real kernel); for
`logm` when there is no negative real eigenvalue (a 2x2 block alone may still
collapse back to `Real` through `_maybe_real`); for `fractional_matrix_power`
when `p` is an integer (the dtype is preserved) or, for a fractional `p`, when
there is no negative real eigenvalue and the Schur form carries no 2x2 block
(a singular matrix with `p > 0` takes the `funm` fallback); for `funm` when
the imaginary part of the result is everywhere negligible. Otherwise the arm
is `Complex`. A complex input always returns `Complex` (the `Real` arm is
unreachable).
```

(Keep the "variant is decided for the whole stack" sentence; it is correct and tested.)

### 4.3 `into_complex`/`into_real` do not exist on complex-input results

The conversion methods are implemented once, for `MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T>, B, D>>` with `T: Float` (`src/traits_def.rs`, `impl<T, B, D>` block). For a complex input the result type is `MatrixFunctionResult<Tensor<Complex<f64>, B, D>, Tensor<Complex<f64>, B, D>>`; calling `into_complex()` or `into_real()` on it fails to compile (verified: E0599 "no method named `into_complex` / `into_real` found for enum `MatrixFunctionResult<...>`"). Current docs that overstate this:

- `blas_impl/fractional_matrix_power.rs` module docs and `blas_impl/funm.rs`: "A complex input also returns the enum, with the `Real` arm unreachable (`into_complex()` hands out the tensor)." — the parenthetical is false as written.
- `src/traits_def.rs`: "convert with `into_complex` (always valid; ...) and `into_real` (an error for the `Complex` arm)" — "always valid" only for a real-input result.

Suggested wording: "For a real input, `into_complex` always succeeds (`Real` becomes `re = x, im = 0` in a fresh tensor, `Complex` passes through) and `into_real` passes the `Real` arm through and errors on the `Complex` arm. For a complex input the result is already complex: destructure `MatrixFunctionResult::Complex(z)` (the `Real` arm is unreachable), and note that the conversion methods are implemented for the real-input result type only." Also mention `#[non_exhaustive]` requires a wildcard in external matches; the tests include the wildcard in every match macro.

### 4.4 `fractional_matrix_power` takes a tuple, not two arguments

Only `fractional_matrix_power((a, p))` compiles (`FractionalMatrixPowerAPI` is implemented for `(Tr, T::Real)`). The module-doc sentence "`p` is a bare real scalar (`fractional_matrix_power(&a, 2.5)`)" is wrong: the call fails with E0061 ("this function takes 1 argument but 2 arguments were supplied") plus E0277 on `&Tensor: FractionalMatrixPowerAPI`. The "Overloads" line at the bottom of that module doc (`fractional_matrix_power((a, p))`) is the correct form. For `f64` inputs use `0.5_f64`/`2.0_f64` (we did); for `f32` the docs say `2.5_f32`, which we did not test.

### 4.5 Device support: CPU BLAS only; `DeviceFaer` does not compile

All four families are implemented in `crates-device/rstsr-openblas/src/linalg_auto_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs` for `DeviceBLAS` (here `DeviceOpenBLAS`); the other CPU-BLAS device crates share the same auto-impl source. Calling any of the four on `DeviceFaer` fails to compile (verified earlier with E0277 unsatisfied trait bounds for `&Tensor<f64, DeviceFaer, IxD>`; no Faer implementation exists in `src/faer_impl/`). So docs that list device support must not claim Faer/generic-device availability; state CPU-BLAS-device support. The shared `doc_draft` harness still needs `--features faer` because the harness itself is gated on that feature; that is a harness detail, not device support for these four.

### 4.6 `funm` defective matrix is silent, and `funm` has no singular check

- `funm(([[1, 1], [0, 1]], exp))` returns `Ok` (no error) with `Real` `[[ 2.718281828459045 0]\n [ 0 2.718281828459045]]`: the superdiagonal value is `0`, not `e`; the exact `[[e, e], [0, e]]` fails allclose at 1e-14; `funm(a) % funm(a)` prints `[[ 7.3890560989306495 0]\n [ 0 7.3890560989306495]]`; `expm` prints `[[ 2.7182818284590455 2.718281828459045]\n [ 0 2.7182818284590455]]`; `funm` vs `expm` allclose at 1e-6 is `false`. This matches the module-doc claim; keep the example exactly.
- `funm(([[0]], ln))` returns `Real` `[[ -inf]]`; there is no singular error (contrast `logm`'s `InvalidValue`). Only layout errors are raised by `funm` in the tested domain. If the `funm` docstring discusses domain errors, phrase it as "no numerical-domain error is raised; non-finite values propagate" (and verify any larger example before pasting; only 1×1 `[[0]]` was pinned here).

### 4.7 Error-message quirk in `rstsr_invalid!` literal bodies

Five errors carry a doubled stringify-style payload in `Error::InvalidValue`: `into_real` on `Complex`, `logm` singular, `fmp` singular negative power, `fmp` not finite, `fmp` not finite integer. The printed body looks like:

```text
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
```

The layout errors (`InvalidLayout`) and the `Lapack GETRF (info = 2)` error have plain bodies. The tests assert the exact bodies including the quirk; if the docs show error text to users, show the clean message (the part after `=`) or just the variant name; do not paste the doubled payload. Also note `fractional_matrix_power` error messages depend on the dispatch: fractional path vs integer path (matrix_power) differ for non-square and singular inputs (§4.8).

### 4.8 `fractional_matrix_power` integer vs fractional dispatch changes error messages

- Non-square `[2, 3]`: `p=0.5` → `fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3`; `p=2.0` → `matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3`.
- Singular with negative power: `p=-0.5` → `fractional_matrix_power: the matrix is singular and the power is negative; no value exists`; `p=-2.0` → `Lapack GETRF (info = 2)`.
- Non-finite: `p=NaN` → `fractional_matrix_power: the power is not finite`; `p=±INFINITY` → `fractional_matrix_power: the power is not a finite integer`.
- Singular with positive fractional `p` is not an error: `[[4, 0], [0, 0]]`, `p=0.5` → `Real` `[[2, 0], [0, 0]]` (`funm` fallback). Suggested doc phrasing: describe integer capture and the `funm` fallback for singular `p > 0`, without promising one specific error body for every dispatch (or pin the bodies above).

### 4.9 `sqrtm` has no singular error; a nilpotent matrix yields `inf`

- `sqrtm([[4, 0], [0, 0]])` → `Real` `[[ 2 0]\n [ 0 0]]`; `sqrtm([[0, 1], [0, 0]])` → `Real` `[[ 0 inf]\n [ 0 0]]`, no error. The module doc says a singular matrix keeps its value (roots on a singular positive semidefinite matrix exist — its example is `sqrtm(diag(1, 0, 0))`, not directly pinned here; a zero 2×2 block root raises the diagonal entries that have no root to `inf`; the accuracy channel is silent) — consistent with the tested values; if the docstring shows a singular example, use these exact values and note no error.
- The module doc's special case "A triangular input with a 2x2 block and a negative eigenvalue keeps its root (`X @ X = a`; SciPy 1.18.1 returns a wrong value there)" was **not** covered by this worker; do not add a printed line for it unless separately verified.
- The real 2×2 block case (`[[0, -2], [2, 0]]` → exact `[[1, -1], [1, 1]]`) is a clean, verified example of the "2x2 block stays Real" rule.

### 4.10 Layout and display details

- Output order follows the device default order (RowMajor → `Cc`, ColMajor → `Ff`); see §3.4 for what the final tests pin directly and what was a probe/source observation. If the prose mentions row/column-major input and output, say that the output uses the device order and `into_complex` preserves the result layout.
- `-0` is a real formatted value: `fmp((diag(2, 4), -1.0))` → `[[ 0.5 -0]\n [ 0 0.25]]`. Avoid calling this matrix "clean" or use a matrix whose inverse has no `-0` (e.g. `[[2, 1], [0, 3]]` gives `[[ 0.5 -0.16666666666666666]\n [ 0 0.3333333333333333]]`).
- `Display` prints `inf`/`-inf` and `a+bi` (no space around `+`); all error messages and layouts use the exact strings in §2/§3. The full `Layout` debug string spans two lines (see the blocks); when a docstring shows "layout", show both lines or just the second.
- 1×1 and empty displays: `[]` for a zero-size matrix; `[[ 2]]` etc. for 1×1. The batch shape stays in `shape()`; the `Display` of an empty batch is `[]`.

### 4.11 `f32` and other overload rows are not covered

Not tested by this worker (do not treat as verified): `f32` inputs and closures over `Complex<f32>`; `TensorView` / `&TensorAny` overload rows (we exercised `&Tensor`, owned `Tensor`, and `view_mut()`; `&Tensor` proves the read-only path, but `TensorView`/`&TensorAny` rows were not directly invoked); transposed/strided non-contiguous matrix slices; 0-D inputs (1-D tested; 0-D not); GPU devices; huge/integer-overflow `p`; `funm` closures that are not `Send + Sync` or that borrow non-`Copy` captures (we tested a `move` capture of an `f64`, i.e. `Copy`); `sqrtm` on a triangular 2×2-block matrix with a negative eigenvalue (module-doc special case). The `expm`/`matrix_power` docstrings are outside this worker's scope (L3-DOCODE-A owns `expm`).

### 4.12 `fractional_matrix_power` integer `p` on a singular matrix with `p=2`

Not pinned in the final tests: we pinned `[[4, 0], [0, 0]]` with `p=0.5` (`[[2, 0], [0, 0]]`) and with `p=-0.5` (error), but not with `p=2.0` (earlier probe printed `[[ 16 0]\n [ 0 0]]`; if the writer wants that line, it must be added to the test and re-run rather than taken from this report). Similarly, we pinned `p=2.0` on `[[-4, 0], [0, 9]]` (`[[16, 0], [0, 81]]`) but not `p=-1.0` on that matrix (earlier probe: `[[ -0.25 0]\n [ 0 0.1111111111111111]]`, not in the final tests).

### 4.13 Cross-file consistency for the L3 writer

- The four `doc_*_docstring_lines_*` tests are the single source for the four `src/docs/*.md` pages. If the writer prefers different example matrices, update the test literals and re-run; do not paste values from memory.
- The `MatrixFunctionResult` region in `src/traits_def.rs` must be consistent with §4.2/§4.3; in particular do not keep "no 2x2 block for `logm`" as an arm rule and do not claim complex-input conversions.
- The module-doc headers in `src/blas_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs` likely need the same corrections as the `src/docs/*.md` pages (scratch sentence, conversion sentence for complex input, bare-scalar `fractional_matrix_power` example, 2×2-block rule for `logm`); this report flags them but the writer owns the prose.
- `expm` outputs appear in `logm`/`funm` tests only as cross-checks and are pinned separately in L3-DOCODE-A; keep the two reports' numbering schemes (`doc_<family>_*_openblas`, `doc_fmp_*_openblas`) as required.

## 5. Reproducibility and integration notes

- Re-run command (identical to §0):

```text
cd /home/a/rstsr_pack/rstsr
RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l3b --release --features faer -- --test-threads=1 --nocapture
```

- To reproduce without a temporary target, add the four `#[path]` modules to `tests/doc_draft.rs` and run `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer -- --test-threads=1 --nocapture`; the four modules do not depend on any other new module. (We did not edit `tests/doc_draft.rs`; the temporary target had exactly the wiring shown in §0.)
- `--test-threads=1` is used for the CPU BLAS device tests per `AGENTS.local.md`; the four files use the default OpenBLAS thread pool for the BLAS calls, and `--nocapture` is required to see the printed lines.
- Determinism: the same command run twice gave byte-identical test stdout; the values are simple 2×2/3×3 matrices and the OpenBLAS reduction order did not vary between runs on this host. If a future OpenBLAS/build changes a last digit, the exact `assert_eq!` will fail loudly (which is the intent: the doc line must be re-pinned).
- The tests run in ~0.02 s.
- Final workspace check (at finish, from the shared checkout):
  - new untracked files from this worker: `rstsr-linalg-traits/tests/doc_draft/{sqrtm,logm,fractional_matrix_power,funm}.rs` (only these four);
  - `rstsr-linalg-traits/tests/tmp_l3b.rs` deleted (not present; would be gitignored by `tmp*` anyway);
  - no tracked file was modified by this worker (the modified tracked files visible in `git status` belong to concurrent agents);
  - no commit/push.
- A copy of the final captured stdout is embedded verbatim in §6.

## 6. Appendix: full captured stdout, grouped by test (all asserted)

Each block is the complete captured output of one test from the final `--nocapture` run; the harness line `test ...::<name> ...` is stripped, and the trailing `ok` is omitted. The first output line of a test appears on the harness's `test ... ... ` line in the raw log and is reconstructed here as the block's first line; all other lines are verbatim. Every line was printed by the test and matched an `assert_eq!`, an `assert!`, a `println!` of a formatted value that was asserted, or `assert_error_body!`.

### sqrtm (13 tests)

#### `doc_sqrtm_2x2_block_openblas`

```text
rotation arm: Real
sqrtm([[0, -1], [1, 0]]):
[[ 0.7071067811865476 -0.7071067811865475]
 [ 0.7071067811865475 0.7071067811865476]]
sqrtm(rotation) % sqrtm(rotation) allclose rotation: true
sqrtm([[0, -2], [2, 0]]):
[[ 1 -1]
 [ 1 1]]
x % x:
[[ 0 -2]
 [ 2 0]]
```

#### `doc_sqrtm_complex_branch_openblas`

```text
arm: Complex
sqrtm([[-4, 0], [0, 9]]):
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
shape: [2, 2]
sqrtm(a) % sqrtm(a) allclose a: true
sqrtm([[1, 2], [3, 4]]):
[[ 0.5536885671459113+0.4643941628390708i 0.8069607270132165-0.21242647876640208i]
 [ 1.2104410905198248-0.31863971814960307i 1.7641296576657364+0.1457544446894677i]]
```

#### `doc_sqrtm_complex_input_openblas`

```text
arm: Complex
sqrtm([[1+1i, 0], [0, 3]]):
[[ 1.0986841134678098+0.45508986056222733i 0+0i]
 [ 0+0i 1.7320508075688772+0i]]
sqrtm(a) % sqrtm(a):
[[ 0.9999999999999997+0.9999999999999999i 0+0i]
 [ 0+0i 2.9999999999999996+0i]]
sqrtm([[1+1i, 2], [0, 3-1i]]):
[[ 1.0986841134678098+0.45508986056222733i 0.6982859167559932-0.04165272839937524i]
 [ 0+0i 1.755317301824428-0.284848784593141i]]
```

#### `doc_sqrtm_conversions_openblas`

```text
real layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
into_complex():
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
shape: [2, 2]
complex layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
col real output:
[[ 2 0.2]
 [ 0 3]]
col real layout: 2-Dim (dyn), contiguous: Ff
shape: [2, 2], stride: [1, 2], offset: 0
col complex layout: 2-Dim (dyn), contiguous: Ff
shape: [2, 2], stride: [1, 2], offset: 0
col into_complex():
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
into_real() on Real ptr same: true
into_real() on Real:
[[ 2 0.2]
 [ 0 3]]
"\"the matrix function is complex for this input; no real form exists\"" = "the matrix function is complex for this input; no real form exists"
Complex -> Complex ptr same: true
Complex -> Complex:
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
```

#### `doc_sqrtm_docstring_lines_openblas`

```text
a:
[[ 4 1]
 [ 0 9]]
sqrtm(a):
[[ 2 0.2]
 [ 0 3]]
sqrtm(a) % sqrtm(a):
[[ 4 1]
 [ 0 9]]
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
arm: Real
sqrtm([[-4, 0], [0, 9]]):
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
arm: Complex
sqrtm([[0, -2], [2, 0]]):
[[ 1 -1]
 [ 1 1]]
arm: Real
x % x:
[[ 0 -2]
 [ 2 0]]
sqrtm(stack):
[[[ 2+0i 0.2+0i]
  [ 0+0i 3+0i]]

 [[ 0+2i 0+0i]
  [ 0+0i 3+0i]]]
slice 0:
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
slice 1:
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
into_complex():
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
into_complex() layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
sqrtm([[1+1i, 0], [0, 3]]):
[[ 1.0986841134678098+0.45508986056222733i 0+0i]
 [ 0+0i 1.7320508075688772+0i]]
sqrtm([[4, 0], [0, 0]]):
[[ 2 0]
 [ 0 0]]
sqrtm([[0, 1], [0, 0]]):
[[ 0 inf]
 [ 0 0]]
sqrtm([[4]]):
[[ 2]]
sqrtm([[]]): shape [0, 0], value:
[]
sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"the matrix function is complex for this input; no real form exists\"" = "the matrix function is complex for this input; no real form exists"
```

#### `doc_sqrtm_general_positive_openblas`

```text
sqrtm([[2, 1], [1, 2]]):
[[ 1.3660254037844384 0.3660254037844386]
 [ 0.3660254037844386 1.3660254037844384]]
shape: [2, 2]
sqrtm(a) % sqrtm(a) allclose a: true
```

#### `doc_sqrtm_non_exhaustive_openblas`

```text
wildcard match arm: Real
wildcard match arm: Complex
```

#### `doc_sqrtm_ownership_openblas`

```text
read-only arm: Real
read-only input unchanged: true
read-only output fresh: true
mutable input same address: true
mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable output fresh: true
owned output fresh: true
col in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
col mutable same address: true
col mutable unchanged: true
col mutable output fresh: true
off-order mutable input unchanged: true
off-order mutable same address: true
off-order output fresh: true
non-square error kind: InvalidLayout
non-square mutable input unchanged after the error: true
non-square mutable same address: true
```

#### `doc_sqrtm_real_positive_openblas`

```text
arm: Real
sqrtm(a):
[[ 2 0.2]
 [ 0 3]]
shape: [2, 2]
layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
sqrtm(a) % sqrtm(a):
[[ 4 1]
 [ 0 9]]
sqrtm([[4, 0], [0, 9]]):
[[ 2 0]
 [ 0 3]]
```

#### `doc_sqrtm_refusals_openblas`

```text
sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
sqrtm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

#### `doc_sqrtm_singular_openblas`

```text
sqrtm([[4, 0], [0, 0]]):
[[ 2 0]
 [ 0 0]]
sqrtm([[0, 1], [0, 0]]):
[[ 0 inf]
 [ 0 0]]
nilpotent arm: Real
```

#### `doc_sqrtm_stack_complex_openblas`

```text
arm: Complex
shape: [2, 2, 2]
layout: 3-Dim (dyn), contiguous: Cc
shape: [2, 2, 2], stride: [4, 2, 1], offset: 0
sqrtm(stack):
[[[ 2+0i 0.2+0i]
  [ 0+0i 3+0i]]

 [[ 0+2i 0+0i]
  [ 0+0i 3+0i]]]
slice 0:
[[ 2+0i 0.2+0i]
 [ 0+0i 3+0i]]
slice 1:
[[ 0+2i 0+0i]
 [ 0+0i 3+0i]]
sqrtm(general stack):
[[[ 1.3660254037844384+0i 0.3660254037844386+0i]
  [ 0.3660254037844386+0i 1.3660254037844384+0i]]

 [[ 0.5536885671459113+0.4643941628390708i 0.8069607270132165-0.21242647876640208i]
  [ 1.2104410905198248-0.31863971814960307i 1.7641296576657364+0.1457544446894677i]]]
general slice 0:
[[ 1.3660254037844384+0i 0.3660254037844386+0i]
 [ 0.3660254037844386+0i 1.3660254037844384+0i]]
```

#### `doc_sqrtm_zero_size_openblas`

```text
sqrtm([[4]]):
[[ 2]]
shape: [1, 1]
zero-size arm: Real
zero-size shape: [0, 0]
zero-size value:
[]
zero-slice batch shape: [2, 0, 0]
zero-slice batch value:
[]
empty-batch arm: Real
empty-batch shape: [0, 2, 2]
empty-batch value:
[]
complex zero-size arm: Complex
complex zero-size shape: [0, 0]
complex zero-size value:
[]
```

### logm (9 tests)

#### `doc_logm_2x2_block_openblas`

```text
rotation arm: Real
logm([[0, -1], [1, 0]]):
[[ -0.0000000000000002220446049250313 -1.5707963267948963]
 [ 1.5707963267948963 -0.0000000000000002220446049250313]]
expm(logm(a)):
[[ 0.0000000000000004440892098500626 -0.9999999999999997]
 [ 0.9999999999999997 0.00000000000000033306690738754696]]
rotation round-trip expm(logm(a)) allclose a: true
logm([[0, -2], [2, 0]]):
[[ 0.693147180559945 -1.5707963267948963]
 [ 1.5707963267948963 0.693147180559945]]
scaled-rotation round-trip expm(logm(b)) allclose b: true
```

#### `doc_logm_complex_branch_openblas`

```text
arm: Complex
logm([[-1, 0], [0, 2]]):
[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
 [ 0+0i 0.6931471805599442+0i]]
expm(logm(a)):
[[ -0.9999999999999998+0.0000000000000001224646799147353i 0+0i]
 [ 0+0i 1.9999999999999978+0i]]
round-trip expm(logm(a)) allclose a: true
3x3 arm: Complex
3x3 shape: [3, 3]
3x3 round-trip expm(logm(b)) allclose b: true
general negative-eigenvalue arm: Complex
general round-trip expm(logm(c)) allclose c: true
```

#### `doc_logm_complex_input_openblas`

```text
complex input arm: Complex
logm([[2+0i, 0+0i], [0+0i, 3+0i]]):
[[ 0.6931471805599453+0i 0+0i]
 [ 0+0i 1.0986122886681098+0i]]
expm(logm(a)):
[[ 2+0i 0+0i]
 [ 0+0i 3.0000000000000004+0i]]
round-trip expm(logm(a)) allclose a: true
logm([[1+1i, 1], [0, 1-1i]]):
[[ 0.3465735902799727+0.7853981633974483i 0.7853981633974483+0i]
 [ 0+0i 0.3465735902799727-0.7853981633974483i]]
round-trip expm(logm(b)) allclose b: true
logm([[1+1i, 2], [0, 3-1i]]):
[[ 0.3465735902799727+0.7853981633974483i 0.9559338370055703-0.15121488078852008i]
 [ 0+0i 1.151292546497023-0.3217505543966422i]]
round-trip expm(logm(c)) allclose c: true
```

#### `doc_logm_docstring_lines_openblas`

```text
a:
[[ 2 1]
 [ 0 3]]
logm(a):
[[ 0.6931471805599453 0.4054651081081643]
 [ 0 1.0986122886681098]]
arm: Real
expm(logm(a)):
[[ 2 0.9999999999999997]
 [ 0 3.000000000000001]]
expm(logm(a)) allclose a: true
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
logm([[1, 0], [0, 2]]):
[[ 0 0]
 [ 0 0.6931471805599453]]
logm([[0, -1], [1, 0]]):
[[ -0.0000000000000002220446049250313 -1.5707963267948963]
 [ 1.5707963267948963 -0.0000000000000002220446049250313]]
rotation arm: Real
logm([[0, -2], [2, 0]]):
[[ 0.693147180559945 -1.5707963267948963]
 [ 1.5707963267948963 0.693147180559945]]
logm([[-1, 0], [0, 2]]):
[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
 [ 0+0i 0.6931471805599442+0i]]
arm: Complex
logm([[2+0i, 0+0i], [0+0i, 3+0i]]):
[[ 0.6931471805599453+0i 0+0i]
 [ 0+0i 1.0986122886681098+0i]]
logm([[1+1i, 1], [0, 1-1i]]):
[[ 0.3465735902799727+0.7853981633974483i 0.7853981633974483+0i]
 [ 0+0i 0.3465735902799727-0.7853981633974483i]]
stack arm: Complex
logm(stack):
[[[ 0+0i 1.0986122886681096+0i]
  [ 0+0i 1.0986122886681098+0i]]

 [[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
  [ 0+0i 0.6931471805599442+0i]]]
slice 0:
[[ 0+0i 1.0986122886681096+0i]
 [ 0+0i 1.0986122886681098+0i]]
slice 1:
[[ -0.0000000000000002636779683484747+3.141592653589793i 0+0i]
 [ 0+0i 0.6931471805599442+0i]]
logm([[2]]):
[[ 0.6931471805599453]]
logm([[]]): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable input same address: true
logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
```

#### `doc_logm_ownership_openblas`

```text
read-only arm: Real
read-only input unchanged: true
read-only output fresh: true
round-trip expm(logm(a)) allclose a: true
mutable input same address: true
mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable output fresh: true
owned output fresh: true
col in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
col mutable same address: true
col mutable unchanged: true
col mutable output fresh: true
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
singular mutable input after the error:
[[ 1 2]
 [ 0 0]]
singular mutable same address: true
singular mutable unchanged: true
```

#### `doc_logm_real_triangular_openblas`

```text
arm: Real
logm([[2, 1], [0, 3]]):
[[ 0.6931471805599453 0.4054651081081643]
 [ 0 1.0986122886681098]]
shape: [2, 2]
layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
expm(logm(a)):
[[ 2 0.9999999999999997]
 [ 0 3.000000000000001]]
round-trip expm(logm(a)) allclose a: true
logm([[1, 2], [0, 3]]):
[[ 0 1.0986122886681096]
 [ 0 1.0986122886681098]]
expm(logm(b)):
[[ 1 2.0000000000000004]
 [ 0 3.000000000000001]]
round-trip expm(logm(b)) allclose b: true
logm([[1, 0], [0, 2]]):
[[ 0 0]
 [ 0 0.6931471805599453]]
expm(logm(d)):
[[ 1 0]
 [ 0 2]]
```

#### `doc_logm_refusals_openblas`

```text
logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
logm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

#### `doc_logm_singular_openblas`

```text
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
"\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"
singular mutable input same address: true
singular mutable input after the error:
[[ 1 0]
 [ 0 0]]
singular mutable input unchanged: true
```

#### `doc_logm_zero_size_openblas`

```text
logm([[2]]):
[[ 0.6931471805599453]]
shape: [1, 1]
logm([[1]]):
[[ 0]]
zero-size arm: Real
zero-size shape: [0, 0]
zero-size value:
[]
zero-slice batch shape: [2, 0, 0]
zero-slice batch value:
[]
empty-batch arm: Real
empty-batch shape: [0, 2, 2]
empty-batch value:
[]
complex zero-size arm: Complex
complex zero-size shape: [0, 0]
complex zero-size value:
[]
```

### fractional_matrix_power (9 tests)

#### `doc_fmp_complex_branch_openblas`

```text
negative-eigenvalue arm: Complex
fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):
[[ 0.00000000000000012246467991473532+2i 0+0i]
 [ 0+0i 3+0i]]
fractional_matrix_power(([[1, 2], [3, 4]], 0.5)):
[[ 0.5536885671459122+0.4643941628390708i 0.8069607270132179-0.21242647876640192i]
 [ 1.2104410905198266-0.3186397181496031i 1.7641296576657388+0.14575444468946758i]]
rotation arm: Complex
fractional_matrix_power((rotation, 0.5)):
[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]
 [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]
```

#### `doc_fmp_complex_input_openblas`

```text
complex fractional arm: Complex
fractional_matrix_power((complex [[4, 1], [0, 9]], 0.5)):
[[ 1.9999999999999964+0i 0.20000000000000004+0i]
 [ 0+0i 3.000000000000005+0i]]
fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
matrix_power((complex b, 2)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
```

#### `doc_fmp_docstring_lines_openblas`

```text
fractional_matrix_power((a, 2.0)):
[[ 7 10]
 [ 15 22]]
arm: Real
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
fractional_matrix_power((b, -1.0)):
[[ 0.5 -0.16666666666666666]
 [ 0 0.3333333333333333]]
b % b^-1:
[[ 1 0]
 [ 0 1]]
fractional_matrix_power((b, 2.0)):
[[ 4 5]
 [ 0 9]]
fractional_matrix_power((diag(2, 4), -1.0)):
[[ 0.5 -0]
 [ 0 0.25]]
fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):
[[ 16 0]
 [ 0 81]]
integer p arm: Real
fractional_matrix_power((diag(4, 9), 0.5)):
[[ 2 0]
 [ 0 3]]
x % x:
[[ 4 0]
 [ 0 9]]
fractional_matrix_power((diag(4, 9), -0.5)):
[[ 0.5 0]
 [ 0 0.3333333333333333]]
fractional_matrix_power(([[4, 1], [0, 9]], 0.5)):
[[ 1.9999999999999964 0.20000000000000004]
 [ 0 3.000000000000005]]
x % x:
[[ 3.999999999999986 1.0000000000000004]
 [ 0 9.00000000000003]]
x % x allclose a: true
fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):
[[ 1.3660254037844384 0.3660254037844386]
 [ 0.3660254037844386 1.3660254037844384]]
fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):
[[ 2 0]
 [ 0 0]]
singular p > 0 arm: Real
fractional_matrix_power(([[-4, 0], [0, 9]], 0.5)):
[[ 0.00000000000000012246467991473532+2i 0+0i]
 [ 0+0i 3+0i]]
fractional p arm: Complex
fractional_matrix_power((rotation, 0.5)):
[[ 0.7071067811865474+0.000000000000000006734631938767465i -0.7071067811865472+0.00000000000000002299347170293092i]
 [ 0.7071067811865472-0.00000000000000002299347170293092i 0.7071067811865474+0.000000000000000006734631938767465i]]
rotation arm: Complex
fractional_matrix_power((complex [[1+1i, 2], [0, 3-1i]], 2.0)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
stack arm: Complex
fractional_matrix_power((stack, 0.5)):
[[[ 1.9999999999999964+0i 0.20000000000000004+0i]
  [ 0+0i 3.000000000000005+0i]]

 [[ 0.00000000000000012246467991473532+2i 0+0i]
  [ 0+0i 3+0i]]]
slice 0:
[[ 1.9999999999999964+0i 0.20000000000000004+0i]
 [ 0+0i 3.000000000000005+0i]]
slice 1:
[[ 0.00000000000000012246467991473532+2i 0+0i]
 [ 0+0i 3+0i]]
fractional_matrix_power(([[4]], 0.5)):
[[ 2]]
fractional_matrix_power(([[4]], 2.0)):
[[ 16]]
fractional_matrix_power([[]], 0.5): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 2 1]
 [ 3 2]]
mutable input unchanged: true
mutable input same address: true
fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"
"\"fractional_matrix_power: the power is not finite\"" = "fractional_matrix_power: the power is not finite"
"\"fractional_matrix_power: the power is not a finite integer\"" = "fractional_matrix_power: the power is not a finite integer"
```

#### `doc_fmp_errors_openblas`

```text
"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"
"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"
Lapack GETRF (info = 2)
"\"fractional_matrix_power: the power is not finite\"" = "fractional_matrix_power: the power is not finite"
"\"fractional_matrix_power: the power is not a finite integer\"" = "fractional_matrix_power: the power is not a finite integer"
"\"fractional_matrix_power: the power is not a finite integer\"" = "fractional_matrix_power: the power is not a finite integer"
```

#### `doc_fmp_fractional_openblas`

```text
p = 0.5 arm: Real
fractional_matrix_power((a, 0.5)):
[[ 1.9999999999999964 0.20000000000000004]
 [ 0 3.000000000000005]]
shape: [2, 2]
layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
x % x:
[[ 3.999999999999986 1.0000000000000004]
 [ 0 9.00000000000003]]
x % x allclose a: true
fractional_matrix_power((diag(4, 9), 0.5)):
[[ 2 0]
 [ 0 3]]
x % x:
[[ 4 0]
 [ 0 9]]
fractional_matrix_power(([[2, 1], [1, 2]], 0.5)):
[[ 1.3660254037844384 0.3660254037844386]
 [ 0.3660254037844386 1.3660254037844384]]
x % x allclose g: true
fractional_matrix_power((diag(4, 9), -0.5)):
[[ 0.5 0]
 [ 0 0.3333333333333333]]
fractional_matrix_power(([[4, 0], [0, 0]], 0.5)):
[[ 2 0]
 [ 0 0]]
```

#### `doc_fmp_integer_openblas`

```text
p = 2.0 arm: Real
fractional_matrix_power((a, 2.0)):
[[ 7 10]
 [ 15 22]]
shape: [2, 2]
layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
matrix_power((a, 2)):
[[ 7 10]
 [ 15 22]]
fractional_matrix_power((b, -1.0)):
[[ 0.5 -0.16666666666666666]
 [ 0 0.3333333333333333]]
b % b^-1:
[[ 1 0]
 [ 0 1]]
fractional_matrix_power((b, 2.0)):
[[ 4 5]
 [ 0 9]]
fractional_matrix_power((b, 0.0)):
[[ 1 0]
 [ 0 1]]
fractional_matrix_power((diag(2, 4), -1.0)):
[[ 0.5 -0]
 [ 0 0.25]]
p = 2.0 on [[-4, 0], [0, 9]] arm: Real
fractional_matrix_power(([[-4, 0], [0, 9]], 2.0)):
[[ 16 0]
 [ 0 81]]
```

#### `doc_fmp_ownership_openblas`

```text
fractional read-only arm: Real
fractional read-only input unchanged: true
fractional read-only output fresh: true
fractional mutable same address: true
fractional mutable input after the call:
[[ 2 1]
 [ 3 2]]
fractional mutable input unchanged: true
fractional mutable output fresh: true
fractional owned output fresh: true
integer read-only input unchanged: true
integer read-only output fresh: true
integer mutable same address: true
integer mutable input after the call:
[[ 2 1]
 [ 3 2]]
integer mutable input unchanged: true
integer mutable output fresh: true
integer owned output fresh: true
col fractional mutable input after the call:
[[ 2 1]
 [ 3 2]]
col fractional mutable same address: true
col fractional mutable unchanged: true
col fractional mutable output fresh: true
non-square error kind: InvalidLayout
non-square mutable input unchanged after the error: true
non-square mutable same address: true
"\"fractional_matrix_power: the matrix is singular and the power is negative; no value exists\"" = "fractional_matrix_power: the matrix is singular and the power is negative; no value exists"
singular mutable input after the error:
[[ 1 2]
 [ 0 0]]
singular mutable same address: true
singular mutable unchanged: true
```

#### `doc_fmp_refusals_openblas`

```text
fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
matrix_power: the matrix must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
fractional_matrix_power: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

#### `doc_fmp_zero_size_openblas`

```text
fractional_matrix_power(([[4]], 0.5)):
[[ 2]]
shape: [1, 1]
fractional_matrix_power(([[4]], 2.0)):
[[ 16]]
zero-size arm: Real
zero-size shape: [0, 0]
zero-size value:
[]
zero-size p=2.0 shape: [0, 0]
zero-size p=2.0 value:
[]
zero-slice batch shape: [2, 0, 0]
zero-slice batch value:
[]
empty-batch arm: Real
empty-batch shape: [0, 2, 2]
empty-batch value:
[]
complex zero-size p=0.5 arm: Complex
complex zero-size shape: [0, 0]
complex zero-size value:
[]
complex zero-size p=2.0 arm: Complex
complex zero-size p=2.0 value:
[]
```

### funm (10 tests)

#### `doc_funm_closure_capture_openblas`

```text
capturing closure arm: Real
funm(([[1, 0], [0, 2]], 2*z)):
[[ 2 0]
 [ 0 4]]
funm(([[1, 2], [0, 3]], z^2)):
[[ 1 8]
 [ 0 9]]
matrix_power((b, 2)):
[[ 1 8]
 [ 0 9]]
funm(([[1, 2], [3, 4]], z^2)):
[[ 7.000000000000001 10.000000000000002]
 [ 15.000000000000004 22.000000000000004]]
```

#### `doc_funm_complex_openblas`

```text
complex exp arm: Complex
funm((complex [[1+1i, 2], [0, 3-1i]], exp)):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305506-4.902591924023433i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
expm(complex a):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305504-4.902591924023432i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
funm vs expm allclose (tol 1e-12): true
funm((complex a, z^2)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
matrix_power((complex a, 2)):
[[ 0+2i 8+0i]
 [ 0+0i 8-6i]]
complex real-valued arm: Complex
funm((complex diag(1, 2), exp)):
[[ 2.718281828459045+0i 0+0i]
 [ 0+0i 7.38905609893065+0i]]
```

#### `doc_funm_defective_openblas`

```text
defective arm: Real
funm(([[1, 1], [0, 1]], exp)):
[[ 2.718281828459045 0]
 [ 0 2.718281828459045]]
matches [[e, 0], [0, e]]: true
matches exact [[e, e], [0, e]]: false
funm(a) % funm(a):
[[ 7.3890560989306495 0]
 [ 0 7.3890560989306495]]
expm([[1, 1], [0, 1]]):
[[ 2.7182818284590455 2.718281828459045]
 [ 0 2.7182818284590455]]
funm vs expm allclose (tol 1e-6): false
```

#### `doc_funm_docstring_lines_openblas`

```text
funm(([[1, 0], [0, 2]], exp)):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
arm: Real
layout:
2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
funm(([[1, 2], [0, 3]], exp)):
[[ 2.718281828459045 17.367255094728623]
 [ 0 20.085536923187668]]
expm([[1, 2], [0, 3]]):
[[ 2.7182818284590455 17.367255094728648]
 [ 0 20.08553692318771]]
funm vs expm allclose (tol 1e-12): true
funm(([[1, 2], [3, 4]], exp)):
[[ 51.96895619870501 74.73656456700321]
 [ 112.10484685050483 164.07380304920983]]
expm([[1, 2], [3, 4]]):
[[ 51.96895619870506 74.73656456700327]
 [ 112.10484685050493 164.07380304920994]]
funm vs expm allclose (tol 1e-12): true
funm(([[1, 2], [0, 3]], z^2)):
[[ 1 8]
 [ 0 9]]
arm: Real
funm(([[1, 1], [0, 1]], exp)):
[[ 2.718281828459045 0]
 [ 0 2.718281828459045]]
arm: Real
matches [[e, 0], [0, e]]: true
funm(a) % funm(a):
[[ 7.3890560989306495 0]
 [ 0 7.3890560989306495]]
expm([[1, 1], [0, 1]]):
[[ 2.7182818284590455 2.718281828459045]
 [ 0 2.7182818284590455]]
funm vs expm allclose (tol 1e-6): false
funm(([[-1, 0], [0, 4]], ln)):
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
arm: Complex
funm(([[1, 0], [0, 2]], cis)):
[[ 0.5403023058681398+0.8414709848078965i 0+0i]
 [ 0+0i -0.4161468365471424+0.9092974268256817i]]
funm(([[0, 0], [0, 0]], cis)):
[[ 1 0]
 [ 0 1]]
arm: Real
funm((complex [[1+1i, 2], [0, 3-1i]], exp)):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305506-4.902591924023433i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
arm: Complex
expm(complex a):
[[ 1.4686939399158851+2.2873552871788423i 14.286159898305504-4.902591924023432i]
 [ 0+0i 10.852261914197959-16.901396535150095i]]
funm vs expm allclose (tol 1e-12): true
stack arm: Complex
funm((stack, ln)):
[[[ 0+0i 1.0986122886681098+0i]
  [ 0+0i 1.0986122886681098+0i]]

 [[ 0+3.141592653589793i 0+0i]
  [ 0+0i 1.3862943611198906+0i]]]
slice 0:
[[ 0+0i 1.0986122886681098+0i]
 [ 0+0i 1.0986122886681098+0i]]
slice 1:
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
funm((stack, exp)):
[[[ 2.718281828459045 17.367255094728623]
  [ 0 20.085536923187668]]

 [[ 2.718281828459045 0]
  [ 0 7.38905609893065]]]
arm: Real
funm(([[1]], exp)):
[[ 2.718281828459045]]
funm(([[-1]], ln)):
[[ 0+3.141592653589793i]]
funm(([[0]], ln)):
[[ -inf]]
ln([[0]]) arm: Real
funm([[]], exp): shape [0, 0], value:
[]
in-order mutable input after the call:
[[ 1 2]
 [ 3 4]]
mutable input unchanged: true
mutable input same address: true
funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
```

#### `doc_funm_exp_real_openblas`

```text
arm: Real
funm((a, exp)):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
shape: [2, 2]
layout: 2-Dim (dyn), contiguous: Cc
shape: [2, 2], stride: [2, 1], offset: 0
expm(a):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
funm == expm: true
funm((b, exp)):
[[ 2.718281828459045 17.367255094728623]
 [ 0 20.085536923187668]]
expm(b):
[[ 2.7182818284590455 17.367255094728648]
 [ 0 20.08553692318771]]
funm vs expm allclose b (tol 1e-12): true
funm((c, exp)):
[[ 51.96895619870501 74.73656456700321]
 [ 112.10484685050483 164.07380304920983]]
expm(c):
[[ 51.96895619870506 74.73656456700327]
 [ 112.10484685050493 164.07380304920994]]
funm vs expm allclose c (tol 1e-12): true
```

#### `doc_funm_genuinely_complex_openblas`

```text
ln arm: Complex
funm(([[-1, 0], [0, 4]], ln)):
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
funm(([[1, 2], [3, 4]], ln)):
[[ -0.3504398139985536+2.3911179544517247i 0.9293512057047018-1.0937621702091038i]
 [ 1.3940268085570526-1.6406432553136556i 1.043586994558499+0.7504746991380689i]]
funm(([[1, 0], [0, 2]], cis)):
[[ 0.5403023058681398+0.8414709848078965i 0+0i]
 [ 0+0i -0.4161468365471424+0.9092974268256817i]]
cis on zero matrix arm: Real
funm(([[0, 0], [0, 0]], cis)):
[[ 1 0]
 [ 0 1]]
```

#### `doc_funm_ownership_openblas`

```text
read-only arm: Real
read-only input unchanged: true
read-only output fresh: true
mutable input same address: true
mutable input after the call:
[[ 1 2]
 [ 3 4]]
mutable input unchanged: true
mutable output fresh: true
owned output fresh: true
col in-order mutable input after the call:
[[ 1 2]
 [ 3 4]]
col mutable same address: true
col mutable unchanged: true
col mutable output fresh: true
non-square error kind: InvalidLayout
non-square mutable input unchanged after the error: true
non-square mutable same address: true
```

#### `doc_funm_refusals_openblas`

```text
funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
funm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

#### `doc_funm_stack_openblas`

```text
ln stack arm: Complex
shape: [2, 2, 2]
layout: 3-Dim (dyn), contiguous: Cc
shape: [2, 2, 2], stride: [4, 2, 1], offset: 0
funm((stack, ln)):
[[[ 0+0i 1.0986122886681098+0i]
  [ 0+0i 1.0986122886681098+0i]]

 [[ 0+3.141592653589793i 0+0i]
  [ 0+0i 1.3862943611198906+0i]]]
slice 0:
[[ 0+0i 1.0986122886681098+0i]
 [ 0+0i 1.0986122886681098+0i]]
slice 1:
[[ 0+3.141592653589793i 0+0i]
 [ 0+0i 1.3862943611198906+0i]]
exp stack arm: Real
funm((stack, exp)):
[[[ 2.718281828459045 17.367255094728623]
  [ 0 20.085536923187668]]

 [[ 2.718281828459045 0]
  [ 0 7.38905609893065]]]
complex stack arm: Complex
funm((complex stack, exp)):
[[[ 2.718281828459045+0i 0+0i]
  [ 0+0i 7.38905609893065+0i]]

 [[ 2.718281828459045+0i 0+0i]
  [ 0+0i 7.38905609893065+0i]]]
```

#### `doc_funm_zero_size_openblas`

```text
funm(([[1]], exp)):
[[ 2.718281828459045]]
shape: [1, 1]
funm(([[-1]], ln)):
[[ 0+3.141592653589793i]]
ln([[0]]) arm: Real
funm(([[0]], ln)):
[[ -inf]]
zero-size arm: Real
zero-size shape: [0, 0]
zero-size value:
[]
zero-slice batch shape: [2, 0, 0]
zero-slice batch value:
[]
empty-batch arm: Real
empty-batch shape: [0, 2, 2]
empty-batch value:
[]
complex zero-size arm: Complex
complex zero-size shape: [0, 0]
complex zero-size value:
[]
```

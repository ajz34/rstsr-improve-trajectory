# L3-DOCODE-A: `doc_draft` evidence for `expm`, `sinm`, `cosm`, `tanm`, `sinhm`, `coshm`, `tanhm`

Status: draft tests written and passing on the CPU-BLAS (`DeviceOpenBLAS`) path; report ready for the L3 writer.

Scope discipline: this worker edited ONLY the seven files listed in §0 and a temporary test target `rstsr-linalg-traits/tests/tmp_l3a.rs` (created and then deleted before finishing). No `src/` file, `Cargo.toml`, `tests/doc_draft.rs`, or other family's `doc_draft` file was touched, and no commit, push, fetch, rebase, or worktree operation was performed. No GPU run was made.

> Workspace note: this checkout is shared with concurrent L3 agents. `git status --short` at finish shows other untracked `tests/doc_draft/*.rs` files (`funm.rs`, `logm.rs`, `sqrtm.rs`, `fractional_matrix_power.rs`) and modified `src/` documentation files that this worker did NOT create or edit. `tests/tmp_l3a.rs` matches `.gitignore` rule `tmp*`, so it never appeared in `git status`; it is confirmed deleted. The seven files below are the complete set of changes from this worker.

## 0. At a glance

| Family | File (under `rstsr-linalg-traits/tests/doc_draft/`) | Lines | Tests | sha256 (prefix) |
| --- | --- | ---: | ---: | --- |
| `expm` | `expm.rs` | 522 | 9 | `1479c46fd326847e` |
| `sinm` | `sinm.rs` | 527 | 9 | `8f982533488ac0dc` |
| `cosm` | `cosm.rs` | 527 | 9 | `21f2b8096a86e9c9` |
| `tanm` | `tanm.rs` | 554 | 9 | `dd7f831e92150d8e` |
| `sinhm` | `sinhm.rs` | 572 | 9 | `0e4fa1997eb498e0` |
| `coshm` | `coshm.rs` | 575 | 9 | `dcc6f596babab706` |
| `tanhm` | `tanhm.rs` | 575 | 9 | `5e3100ec30a9f197` |
| **total** | 7 files | **3852** | **63** | |

Full sha256 values:

```text
1479c46fd326847ee29b98423c169ac01deaddbce1c4fd5b873c4c4675650e85  rstsr-linalg-traits/tests/doc_draft/expm.rs
8f982533488ac0dc0eb4e4cdf25bbd5562e7d5f40ca24f874d716e327324f292  rstsr-linalg-traits/tests/doc_draft/sinm.rs
21f2b8096a86e9c95b98c21f41614131ecf5300ed86d6f5d8331d5266832f890  rstsr-linalg-traits/tests/doc_draft/cosm.rs
dd7f831e92150d8e24ae5c09280b2e425028ae9174e861889a946c942dd5c8a5  rstsr-linalg-traits/tests/doc_draft/tanm.rs
0e4fa1997eb498e000433045166f81c45faf9cabf759dead93e38a8adca0734d  rstsr-linalg-traits/tests/doc_draft/sinhm.rs
dcc6f596babab706346a33e717c7e926347cf620c1fb8b270c49ef327b37ccbb  rstsr-linalg-traits/tests/doc_draft/coshm.rs
5e3100ec30a9f197b2736abacdcf0d4ec87a5c25f3b5087f002eeeb662dc5205  rstsr-linalg-traits/tests/doc_draft/tanhm.rs
```

- Exact command (run from `/home/a/rstsr_pack/rstsr`):

```text
RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l3a --release --features faer -- --test-threads=1 --nocapture
```

- Final result: `test result: ok. 63 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out` (the harness reports `finished in 0.03s` on the recorded run).
- Two consecutive `--nocapture` runs produced **byte-identical** stdout for all 63 tests (the repeat determinism run was `RSTSR_DEV=1 cargo test ...`; `RUST_BACKTRACE=1` has no effect on passing output, and the blocks in §2–§3 match both runs).
- `rustfmt --edition 2021 --check` is clean on all seven files; the build emitted no warning from these modules (the only warning is the pre-existing build-script notice `RSTSR_DEV set but libopenblas was not found in ...`, present in unrelated runs too).
- Devices/orders exercised: `DeviceOpenBLAS` (default order RowMajor), an explicit `RowMajor` device and an explicit `ColMajor` device for the stack/zero-size tests; `f64` and `num::Complex<f64>` dtypes. Other CPU-BLAS devices (MKL, BLIS, AOCL, KML, Accelerate) share the same `linalg_auto_impl/<family>.rs` source (source inspection only; not run). `DeviceFaer` does **not** compile these calls (§4.12).
- Test conventions: `assert_allclose!` shape-checks before `rt::allclose(..., Some(tol))`; `assert_error_body!` prints and asserts the primary message with the `Error::<Variant> : ` prefix stripped (same pattern as `schur.rs`); every other displayed line goes through `assert_eq!`, `assert_fact!`, or `assert_error_body!`. Because `Some(tol)` sets only `rtol` and the default `atol` is `1e-8`, the identity tests additionally assert explicit `max_abs_diff` bounds and pin the exact formatted residuals.

Deterministic inputs used throughout:

- `N = [[0, 1], [0, 0]]` (nilpotent; exact integer closed forms for all seven families)
- `G = [[1, 2], [3, 4]]` (general real 2x2 for identities/ownership)
- `R = [[0, -1], [1, 0]]` (rotation; eigenvalues `±i`)
- complex nilpotent `[[0, 1+1i], [0, 0]]`, and complex `CG = [[i, 1], [0, 2i]]` for complex identities
- stack data: three matrices `N`, `0`, `2N`, built as RowMajor `[3, 2, 2]` and ColMajor `[2, 2, 3]`

## 1. Test layout and per-family test tables

### 1.1 Shared nine-test shape (every family)

| Suffix | What the test establishes |
| --- | --- |
| `_real_openblas` | Exact nilpotent real example: prints the result and asserts the full `Display` string, shape, and exact element values; then the rotation `R`: same display assertion plus an analytic closed-form check with an explicit max-abs residual. |
| `_complex_openblas` | Complex nilpotent example: prints result, asserts full `Display` string, complex dtype, exact values, read-only input unchanged, output buffer fresh. |
| `_scalar_openblas` | `1 x 1` slices `[[0]]` and `[[0.5]]`: prints both results, asserts their `Display` strings and values against the scalar function (residual asserted). |
| `_stack_orders_openblas` | Same three matrices as RowMajor `[3, 2, 2]` and ColMajor `[2, 2, 3]`: prints both `shape()` strings and both full stack displays, and asserts each per-slice display in both orders. |
| `_ownership_openblas` | Read-only `&TensorAny`, read-only view, in-order `TensorMut`, off-order `TensorMut`, and owned `Tensor`: buffer/pointer/freshness facts asserted and printed. |
| `_zero_size_openblas` | `[0, 0]` zero-size matrix axis and `[0, 2, 2]` empty batch (plus ColMajor `[0, 0]` / `[2, 2, 0]`): returned shapes and `Ok` status. |
| `_refusals_openblas` | `InvalidLayout` bodies for a non-square `[2, 3]` slice, 1-D, 0-D, and a `[2, 2, 3]` non-square batch. |
| `_identities_openblas` | Family-specific identities on `G` and `CG`, target dtype assertions, real-never-complex check, and exact formatted residuals. |
| `_docstring_lines_openblas` | One `assert_eq!` on a single string containing every docstring-ready output line (blocks in §2). |

### 1.2 `expm`

| Test | One-line description |
| --- | --- |
| `doc_expm_real_openblas` | `N` exact display/values + `R` display and analytic `expm(R)` check. |
| `doc_expm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_expm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `expm(0.5)`. |
| `doc_expm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_expm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_expm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_expm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_expm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_expm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Identities: `expm(diag(1, 2)) == diag(exp(1), exp(2))` (residual `0.000e0`), `expm(-A) % expm(A) == I` (`9.746e-15`), `expm(A) % expm(-A) == I` (`2.291e-14`), complex round trip (`3.342e-16`).

### 1.3 `sinm`

| Test | One-line description |
| --- | --- |
| `doc_sinm_real_openblas` | `N` exact display/values + `R` display and analytic `sinm(R)` check. |
| `doc_sinm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_sinm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `sinm(0.5)`. |
| `doc_sinm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_sinm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_sinm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_sinm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_sinm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_sinm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Identities: `sinm(A)^2 + cosm(A)^2 == I` (`3.331e-16`), `sinm % cosm == cosm % sinm` (`5.551e-17`), `expm(i A) == cosm(A) + i sinm(A)` (`0.000e0`), complex `sinm^2 + cosm^2 == I` (`1.776e-15`).

### 1.4 `cosm`

| Test | One-line description |
| --- | --- |
| `doc_cosm_real_openblas` | `N` exact display/values + `R` display and analytic `cosm(R)` check. |
| `doc_cosm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_cosm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `cosm(0.5)`. |
| `doc_cosm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_cosm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_cosm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_cosm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_cosm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_cosm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Same identity set as `sinm` (the implemented composition is `expm(i A)` real/imag parts), including complex `sinm^2 + cosm^2 == I` (`1.776e-15`).

### 1.5 `tanm`

| Test | One-line description |
| --- | --- |
| `doc_tanm_real_openblas` | `N` exact display/values + `R` display and analytic `tanm(R)` check. |
| `doc_tanm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_tanm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `tanm(0.5)`. |
| `doc_tanm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_tanm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_tanm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_tanm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_tanm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_tanm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Identities: `sinm^2 + cosm^2 == I` (`3.331e-16`), implemented solve `cosm % tanm == sinm` (`2.776e-17`), `tanm % cosm == sinm` (`1.110e-16`), `tanm == sinm % inv(cosm)` (`1.110e-16`), `expm(i A)` composition (`0.000e0`), complex `cosm % tanm == sinm` (`0.000e0`).

### 1.6 `sinhm`

| Test | One-line description |
| --- | --- |
| `doc_sinhm_real_openblas` | `N` exact display/values + `R` display and analytic `sinhm(R)` check. |
| `doc_sinhm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_sinhm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `sinhm(0.5)`. |
| `doc_sinhm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_sinhm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_sinhm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_sinhm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_sinhm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_sinhm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Identities: `coshm + sinhm == expm(A)` (`0.000e0`), `coshm - sinhm == expm(-A)` (`1.060e-14`), `coshm^2 - sinhm^2 == I` (`1.819e-12`), `coshm % tanhm == sinhm` (`0.000e0`), `tanhm % coshm == sinhm` (`7.034e-13`); complex counterparts (`3.331e-16`, `0.000e0`, `0.000e0`, `1.804e-16`).

### 1.7 `coshm`

| Test | One-line description |
| --- | --- |
| `doc_coshm_real_openblas` | `N` exact display/values + `R` display and analytic `coshm(R)` check. |
| `doc_coshm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_coshm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `coshm(0.5)`. |
| `doc_coshm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_coshm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_coshm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_coshm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_coshm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_coshm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Same hyperbolic identity set as `sinhm`.

### 1.8 `tanhm`

| Test | One-line description |
| --- | --- |
| `doc_tanhm_real_openblas` | `N` exact display/values + `R` display and analytic `tanhm(R)` check. |
| `doc_tanhm_complex_openblas` | complex nilpotent `[[0, 1+1i], [0, 0]]`: display, dtype, values, read-only unchanged, fresh output. |
| `doc_tanhm_scalar_openblas` | `1 x 1` `[[0]]` and `[[0.5]]` display/value vs scalar `tanhm(0.5)`. |
| `doc_tanhm_stack_orders_openblas` | RowMajor `[3, 2, 2]` vs ColMajor `[2, 2, 3]`: shape strings, full displays, per-slice values. |
| `doc_tanhm_ownership_openblas` | read-only `&TensorAny`/view, in-order and off-order `TensorMut`, owned `Tensor`: buffer and pointer facts. |
| `doc_tanhm_zero_size_openblas` | `[0, 0]` and empty batch `[0, 2, 2]` (and ColMajor counterparts): shapes and `Ok`. |
| `doc_tanhm_refusals_openblas` | `[2, 3]`, 1-D, 0-D, `[2, 2, 3]` rejections with exact `InvalidLayout` bodies. |
| `doc_tanhm_identities_openblas` | family identities on `G` and `CG`, dtypes, exact residuals. |
| `doc_tanhm_docstring_lines_openblas` | one-string assertion of all docstring-ready output lines (§2). |

Same hyperbolic identity set as `sinhm`, with the implemented solve `coshm % tanhm == sinhm` (`0.000e0`).

## 2. Docstring-ready output blocks (verbatim; all asserted)

Each block below is the exact stdout of `doc_<family>_docstring_lines_openblas`, which builds the lines and asserts their concatenation with one `assert_eq!(block, "...")`. The label lines (`<family>([[0, 1], [0, 0]]):`, `row-major shape:`, `... error:`, etc.) are part of the asserted block; the matrix and message lines are the real displayed output. The writer may paste a subset of these lines; keep the displayed output text verbatim. Note the `1 x 1` display spelling `[[ 1]]` / `[[ 0]]` (no space before `]]`).

### 2.1 `expm`

```text
expm([[0, 1], [0, 0]]):
[[ 1 1]
 [ 0 1]]
expm([[0, -1], [1, 0]]):
[[ 0.5403023058681397 -0.8414709848078965]
 [ 0.8414709848078965 0.5403023058681397]]
expm([[0, 1+1i], [0, 0]]):
[[ 1+0i 1+1i]
 [ 0+0i 1+0i]]
expm([[0]]):
[[ 1]]
expm([[0.5]]):
[[ 1.6487212707001282]]
expm([[1, 0], [0, 2]]):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 1 1]
  [ 0 1]]

 [[ 1 0]
  [ 0 1]]

 [[ 1 2]
  [ 0 1]]]
column-major stack:
[[[ 1 1 1]
  [ 1 0 2]]

 [[ 0 0 0]
  [ 1 1 1]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: expm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: expm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.2 `sinm`

```text
sinm([[0, 1], [0, 0]]):
[[ 0 1]
 [ 0 0]]
sinm([[0, -1], [1, 0]]):
[[ 0 -1.1752011936438016]
 [ 1.1752011936438016 0]]
sinm([[0, 1+1i], [0, 0]]):
[[ 0+-0i 1+1i]
 [ 0+-0i 0+-0i]]
sinm([[0]]):
[[ 0]]
sinm([[0.5]]):
[[ 0.479425538604203]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 0 1]
  [ 0 0]]

 [[ 0 0]
  [ 0 0]]

 [[ 0 2]
  [ 0 0]]]
column-major stack:
[[[ 0 0 0]
  [ 1 0 2]]

 [[ 0 0 0]
  [ 0 0 0]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: sinm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: sinm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.3 `cosm`

```text
cosm([[0, 1], [0, 0]]):
[[ 1 0]
 [ 0 1]]
cosm([[0, -1], [1, 0]]):
[[ 1.543080634815244 0]
 [ 0 1.5430806348152437]]
cosm([[0, 1+1i], [0, 0]]):
[[ 1+0i 0+0i]
 [ 0+0i 1+0i]]
cosm([[0]]):
[[ 1]]
cosm([[0.5]]):
[[ 0.8775825618903728]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 1 0]
  [ 0 1]]

 [[ 1 0]
  [ 0 1]]

 [[ 1 0]
  [ 0 1]]]
column-major stack:
[[[ 1 1 1]
  [ 0 0 0]]

 [[ 0 0 0]
  [ 1 1 1]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: cosm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: cosm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.4 `tanm`

```text
tanm([[0, 1], [0, 0]]):
[[ 0 1]
 [ 0 0]]
tanm([[0, -1], [1, 0]]):
[[ 0 -0.761594155955765]
 [ 0.7615941559557651 0]]
tanm([[0, 1+1i], [0, 0]]):
[[ 0+0i 1+1i]
 [ 0+0i 0+0i]]
tanm([[0]]):
[[ 0]]
tanm([[0.5]]):
[[ 0.5463024898437905]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 0 1]
  [ 0 0]]

 [[ 0 0]
  [ 0 0]]

 [[ 0 2]
  [ 0 0]]]
column-major stack:
[[[ 0 0 0]
  [ 1 0 2]]

 [[ 0 0 0]
  [ 0 0 0]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.5 `sinhm`

```text
sinhm([[0, 1], [0, 0]]):
[[ 0 1]
 [ 0 0]]
sinhm([[0, -1], [1, 0]]):
[[ 0 -0.8414709848078965]
 [ 0.8414709848078965 0]]
sinhm([[0, 1+1i], [0, 0]]):
[[ 0+0i 1+1i]
 [ 0+0i 0+0i]]
sinhm([[0]]):
[[ 0]]
sinhm([[0.5]]):
[[ 0.5210953054937474]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 0 1]
  [ 0 0]]

 [[ 0 0]
  [ 0 0]]

 [[ 0 2]
  [ 0 0]]]
column-major stack:
[[[ 0 0 0]
  [ 1 0 2]]

 [[ 0 0 0]
  [ 0 0 0]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: sinhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: sinhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.6 `coshm`

```text
coshm([[0, 1], [0, 0]]):
[[ 1 0]
 [ 0 1]]
coshm([[0, -1], [1, 0]]):
[[ 0.5403023058681397 0]
 [ 0 0.5403023058681397]]
coshm([[0, 1+1i], [0, 0]]):
[[ 1+0i 0+0i]
 [ 0+0i 1+0i]]
coshm([[0]]):
[[ 1]]
coshm([[0.5]]):
[[ 1.1276259652063807]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 1 0]
  [ 0 1]]

 [[ 1 0]
  [ 0 1]]

 [[ 1 0]
  [ 0 1]]]
column-major stack:
[[[ 1 1 1]
  [ 0 0 0]]

 [[ 0 0 0]
  [ 1 1 1]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: coshm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: coshm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

### 2.7 `tanhm`

```text
tanhm([[0, 1], [0, 0]]):
[[ 0 1]
 [ 0 0]]
tanhm([[0, -1], [1, 0]]):
[[ 0 -1.5574077246549025]
 [ 1.5574077246549025 0]]
tanhm([[0, 1+1i], [0, 0]]):
[[ 0+0i 1+1i]
 [ 0+0i 0+0i]]
tanhm([[0]]):
[[ 0]]
tanhm([[0.5]]):
[[ 0.4621171572600098]]
row-major shape: [3, 2, 2]
column-major shape: [2, 2, 3]
row-major stack:
[[[ 0 1]
  [ 0 0]]

 [[ 0 0]
  [ 0 0]]

 [[ 0 2]
  [ 0 0]]]
column-major stack:
[[[ 0 0 0]
  [ 1 0 2]]

 [[ 0 0 0]
  [ 0 0 0]]]
zero-size shape: [0, 0]
empty-batch shape: [0, 2, 2]
column-major zero-size shape: [0, 0]
column-major empty-batch shape: [2, 2, 0]
zero-size and empty batch return Ok: true
non-square error: tanhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
1-D error: linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
0-D error: linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim
non-square batch error: tanhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3
```

## 3. Supporting asserted outputs

### 3.1 Rotation residual facts (real test; `R = [[0, -1], [1, 0]]`)

`R` has eigenvalues `±i`, so the closed forms are the swapped trig/hyperbolic ones. The printed `Display` strings for `R` are in §2; the analytic residuals are:

| Family | Analytic form | Asserted residual line |
| --- | --- | --- |
| `expm` | `cos(1) I + sin(1) R` | `max \|expm(R) - (cos(1) I + sin(1) R)\| = 1.110e-16` |
| `sinm` | `sinh(1) R` | `max \|sinm(R) - (sinh(1) R)\| = 2.220e-16` |
| `cosm` | `cosh(1) I` | `max \|cosm(R) - (cosh(1) I)\| = 2.220e-16` |
| `tanm` | `tanh(1) R` | `max \|tanm(R) - (tanh(1) R)\| = 2.220e-16` |
| `sinhm` | `sin(1) R` | `max \|sinhm(R) - (sin(1) R)\| = 0.000e0` |
| `coshm` | `cos(1) I` | `max \|coshm(R) - (cos(1) I)\| = 1.110e-16` |
| `tanhm` | `tan(1) R` | `max \|tanhm(R) - (tan(1) R)\| = 2.220e-16` |

The tests assert `max_abs_diff <= 1e-14` in addition to `rt::allclose(..., Some(1e-14))`.

### 3.2 `1 x 1` scalar-case residuals

| Family | Result at `[[0]]` | Result at `[[0.5]]` | Asserted scalar residual line |
| --- | --- | --- | --- |
| `expm` | `[[ 1]]` | `[[ 1.6487212707001282]]` | `max \|1 x 1 result - scalar expm(0.5)\| = 0.000e0` |
| `sinm` | `[[ 0]]` | `[[ 0.479425538604203]]` | `max \|1 x 1 result - scalar sinm(0.5)\| = 0.000e0` |
| `cosm` | `[[ 1]]` | `[[ 0.8775825618903728]]` | `max \|1 x 1 result - scalar cosm(0.5)\| = 0.000e0` |
| `tanm` | `[[ 0]]` | `[[ 0.5463024898437905]]` | `max \|1 x 1 result - scalar tanm(0.5)\| = 0.000e0` |
| `sinhm` | `[[ 0]]` | `[[ 0.5210953054937474]]` | `max \|1 x 1 result - scalar sinhm(0.5)\| = 0.000e0` |
| `coshm` | `[[ 1]]` | `[[ 1.1276259652063807]]` | `max \|1 x 1 result - scalar coshm(0.5)\| = 0.000e0` |
| `tanhm` | `[[ 0]]` | `[[ 0.4621171572600098]]` | `max \|1 x 1 result - scalar tanhm(0.5)\| = 5.551e-17` |

Observed: at `[[0]]` the result is exactly the scalar value (`1` or `0`) for all seven families; at `[[0.5]]` six families match the scalar `f64` method with residual `0.000e0`, while `tanhm` differs by one ULP (`0.4621171572600098` vs scalar `tanh(0.5) = 0.46211715726000974`, residual `5.551e-17`).

### 3.3 Identities, dtypes and the real-never-complex fact

For every family the identity tests compile-time bind the result to `&Tensor<f64, DeviceOpenBLAS, IxD>` for real input and to `&Tensor<num::Complex<f64>, DeviceOpenBLAS, IxD>` for complex input, and additionally assert `!format!("{result}").contains('i')` for real results. Observed facts:

- **Real input never yields a complex result.** Output dtype equals input dtype: real `f64` in -> `Tensor<f64, DeviceOpenBLAS, IxD>` out; `Complex<f64>` in -> `Tensor<Complex<f64>, DeviceOpenBLAS, IxD>` out. Printed real outputs contain no `i`; complex outputs print `a+bi`.
- **`expm`**: `expm(diag(1, 2)) == diag(exp(1), exp(2))` exactly (residual `0.000e0`); `expm(-A) % expm(A) == I` residual `9.746e-15`; `expm(A) % expm(-A) == I` residual `2.291e-14`; complex round trip residual `3.342e-16`.
- **`sinm` / `cosm`**: composed from `expm(i A)` (and `expm(-i A)` only for complex inputs). For a real input, `cosm` takes the real part and `sinm` the imaginary part of the single `expm(i A)` evaluation; for a complex input, `cosm = 0.5 (expm(i A) + expm(-i A))` and `sinm = -0.5 i (expm(i A) - expm(-i A))`. On real `G`: `expm(i A) == cosm(A) + i sinm(A)` residual `0.000e0`; `sinm(A)^2 + cosm(A)^2 == I` residual `3.331e-16`; `sinm % cosm == cosm % sinm` residual `5.551e-17`. On complex `CG`: `sinm^2 + cosm^2 == I` residual `1.776e-15`.
- **`tanm`**: implemented as `solve(cosm, sinm)`; `cosm(A) % tanm(A) == sinm(A)` residual `2.776e-17`, `tanm(A) % cosm(A) == sinm(A)` residual `1.110e-16`, `tanm(A) == sinm(A) % inv(cosm(A))` residual `1.110e-16`; `expm(i A)` composition residual `0.000e0`; complex `cosm % tanm == sinm` residual `0.000e0`.
- **`sinhm` / `coshm` / `tanhm`**: `coshm = 0.5 (expm(A) + expm(-A))`, `sinhm = 0.5 (expm(A) - expm(-A))`, and `tanhm` solves `coshm % X = sinhm` through GESV. `coshm(A) + sinhm(A) == expm(A)` residual `0.000e0`; `coshm(A) - sinhm(A) == expm(-A)` residual `1.060e-14`; `coshm(A)^2 - sinhm(A)^2 == I` residual `1.819e-12` (large entries ~80 make this larger than machine eps); `coshm(A) % tanhm(A) == sinhm(A)` residual `0.000e0`; `tanhm(A) % coshm(A) == sinhm(A)` residual `7.034e-13`. Complex counterparts: `coshm^2 - sinhm^2 - I` `3.331e-16`, `coshm + sinhm - expm(A)` `0.000e0`, `coshm - sinhm - expm(-A)` `0.000e0`, `coshm % tanhm - sinhm` `1.804e-16`.
- Note: `rt::allclose(..., Some(1e-12))` uses the default `atol = 1e-8`, so it is loose; the tests also assert explicit `max_abs_diff <=` bounds (`1e-12`, and `1e-10` for the real hyperbolic difference) and pin the exact formatted residuals printed above. Do not describe the hyperbolic identity as holding to `1e-12` in absolute terms on a general matrix; the observed residual on `G` is `1.819e-12`.

Verbatim identity-test output blocks:

```text
# doc_expm_identities_openblas
expm([[1, 0], [0, 2]]):
[[ 2.718281828459045 0]
 [ 0 7.38905609893065]]
max |expm(diag(1, 2)) - diag(exp(1), exp(2))| = 0.000e0
real input yields a real f64 result: true
max |expm(-A) % expm(A) - I| = 9.746e-15
max |expm(A) % expm(-A) - I| = 2.291e-14
max |expm(-A) % expm(A) - I| (complex A) = 3.342e-16
complex input yields a complex result: true
```

```text
# doc_sinm_identities_openblas
real input yields a real f64 result: true
max |sinm(A)^2 + cosm(A)^2 - I| = 3.331e-16
max |sinm(A) % cosm(A) - cosm(A) % sinm(A)| = 5.551e-17
max |expm(i A) - (cosm(A) + i sinm(A))| = 0.000e0
complex input yields a complex result: true
max |sinm(A)^2 + cosm(A)^2 - I| (complex A) = 1.776e-15
```

```text
# doc_cosm_identities_openblas
real input yields a real f64 result: true
max |sinm(A)^2 + cosm(A)^2 - I| = 3.331e-16
max |sinm(A) % cosm(A) - cosm(A) % sinm(A)| = 5.551e-17
max |expm(i A) - (cosm(A) + i sinm(A))| = 0.000e0
complex input yields a complex result: true
max |sinm(A)^2 + cosm(A)^2 - I| (complex A) = 1.776e-15
```

```text
# doc_tanm_identities_openblas
real input yields a real f64 result: true
max |sinm(A)^2 + cosm(A)^2 - I| = 3.331e-16
max |cosm(A) % tanm(A) - sinm(A)| = 2.776e-17
max |tanm(A) % cosm(A) - sinm(A)| = 1.110e-16
max |tanm(A) - sinm(A) % inv(cosm(A))| = 1.110e-16
max |expm(i A) - (cosm(A) + i sinm(A))| = 0.000e0
complex input yields a complex result: true
max |cosm(A) % tanm(A) - sinm(A)| (complex A) = 0.000e0
```

```text
# doc_sinhm_identities_openblas
real input yields a real f64 result: true
max |coshm(A) + sinhm(A) - expm(A)| = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| = 1.060e-14
max |coshm(A)^2 - sinhm(A)^2 - I| = 1.819e-12
max |coshm(A) % tanhm(A) - sinhm(A)| = 0.000e0
max |tanhm(A) % coshm(A) - sinhm(A)| = 7.034e-13
complex input yields a complex result: true
max |coshm(A)^2 - sinhm(A)^2 - I| (complex A) = 3.331e-16
max |coshm(A) + sinhm(A) - expm(A)| (complex A) = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| (complex A) = 0.000e0
max |coshm(A) % tanhm(A) - sinhm(A)| (complex A) = 1.804e-16
```

```text
# doc_coshm_identities_openblas
real input yields a real f64 result: true
max |coshm(A) + sinhm(A) - expm(A)| = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| = 1.060e-14
max |coshm(A)^2 - sinhm(A)^2 - I| = 1.819e-12
max |coshm(A) % tanhm(A) - sinhm(A)| = 0.000e0
max |tanhm(A) % coshm(A) - sinhm(A)| = 7.034e-13
complex input yields a complex result: true
max |coshm(A)^2 - sinhm(A)^2 - I| (complex A) = 3.331e-16
max |coshm(A) + sinhm(A) - expm(A)| (complex A) = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| (complex A) = 0.000e0
max |coshm(A) % tanhm(A) - sinhm(A)| (complex A) = 1.804e-16
```

```text
# doc_tanhm_identities_openblas
real input yields a real f64 result: true
max |coshm(A) + sinhm(A) - expm(A)| = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| = 1.060e-14
max |coshm(A)^2 - sinhm(A)^2 - I| = 1.819e-12
max |coshm(A) % tanhm(A) - sinhm(A)| = 0.000e0
max |tanhm(A) % coshm(A) - sinhm(A)| = 7.034e-13
complex input yields a complex result: true
max |coshm(A)^2 - sinhm(A)^2 - I| (complex A) = 3.331e-16
max |coshm(A) + sinhm(A) - expm(A)| (complex A) = 0.000e0
max |coshm(A) - sinhm(A) - expm(-A)| (complex A) = 0.000e0
max |coshm(A) % tanhm(A) - sinhm(A)| (complex A) = 1.804e-16
```

### 3.4 Ownership and scratch facts

All nine fact lines are identical for all seven families; each is printed and asserted (and the underlying pointer/buffer checks are separate `assert!`s):

```text
read-only &TensorAny input unchanged: true
read-only output is fresh: true
in-order TensorMut input unchanged: true
in-order TensorMut input pointer stable: true
in-order TensorMut output is fresh: true
off-order TensorMut input unchanged: true
off-order TensorMut output is fresh: true
owned Tensor output is fresh: true
owned Tensor result matches the before-copy: true
```

Per input kind (verified for each family on `G = [[1, 2], [3, 4]]`, plus read-only checks in the complex test):

- **Read-only `&TensorAny`** (`&a`, where `a: Tensor<f64, DeviceOpenBLAS, IxD>`): only read; buffer equals the before-copy (`a.raw() == a_before.raw()`); output is a fresh allocation (`out_ptr != a_ptr`). The read-only view form `a.view()` behaves the same.
- **In-order `TensorMut`** (`m.view_mut()`, C-contiguous under the RowMajor device): **not modified**; `m.raw() == m_before.raw()` exact, `m.storage().as_ptr()` unchanged, output fresh, output display equals the read-only path. This differs from destructive families such as `eig`/`schur`, where in-order mutable inputs are overwritten in place.
- **Off-order `TensorMut`** (F-contiguous `[[1, 2], [3, 4]]` stored as `[1, 3, 2, 4]` under the RowMajor device): copied into a work buffer and **not written back**; buffer unchanged, pointer stable, output fresh and equal to the read-only path.
- **Owned `Tensor`** (`rt::linalg::<family>(owned)`): consumed; the returned result is a **fresh** allocation (the old `owned.storage().as_ptr()` is not reused), and its display equals the pure result of a copy taken before the call (`let owned_before = owned.to_owned();` then `family(&owned_before)`). Caveat: the moved input buffer itself cannot be inspected after the call in safe Rust; the observed ownership facts are output freshness (an in-place family would return the same allocation, as `matrix_power` does) and equality with the before-copy. Source inspection agrees: `overwritable_convert_with_order` may hand an in-order mutable/owned input back as a `TensorMutable::Mut` work view, but the matfun stack code only reads it through `converted.view()`, never calls `clone_to_mut` on it, and each per-slice kernel allocates fresh buffers.
- **No input is modified** in any tested form; the output never aliases an input.

### 3.5 Zero-size behavior

No error occurs in any of the four empty cases; the panicking call returns an empty tensor and the fallible `_f` call returns `Ok`. Observed shapes:

| Input | Order | Output shape | Error? |
| --- | --- | --- | --- |
| `[0, 0]` | RowMajor (default) | `[0, 0]` | none |
| `[0, 2, 2]` (empty batch) | RowMajor | `[0, 2, 2]` | none |
| `[0, 0]` | ColMajor | `[0, 0]` | none |
| `[2, 2, 0]` (empty batch) | ColMajor | `[2, 2, 0]` | none |

The output keeps the input shape/order and the input dtype; the zero-size/empty-batch branch returns before any driver call (source: `if n == 0 || n_batch == 0` in `ref_impl_blas.rs`).

### 3.6 Refusal behavior

All refusals are `RSTSRError::InvalidLayout`; the `Display` prefix contains the source location. The full `Display` recorded in the probe run (before concurrent doc edits; the source line shifts with edits and is NOT asserted by the tests) was:

```text
Error { inner: InvalidLayout("rstsr-linalg-traits/src/ref_impl_blas.rs:1507: Error::InvalidLayout : expm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3"), backtrace: None }
```

(`assert_error_body!` strips the `.../Error::InvalidLayout : ` tag and asserts the exact body; the body is stable, the path/line prefix is not.)

| Case | Exact message body |
| --- | --- |
| `expm`, non-square `[2, 3]` | `expm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `sinm`, non-square `[2, 3]` | `sinm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `cosm`, non-square `[2, 3]` | `cosm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `tanm`, non-square `[2, 3]` | `tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `sinhm`, non-square `[2, 3]` | `sinhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `coshm`, non-square `[2, 3]` | `coshm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `tanhm`, non-square `[2, 3]` | `tanhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| all seven, 1-D `[2]` | `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| all seven, 0-D `[]` | `linalg: expected at least 2 dimensions, got 0 : ndim >= inner_ndim` |
| `expm`, batch `[2, 2, 3]` | `expm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `sinm`, batch `[2, 2, 3]` | `sinm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `cosm`, batch `[2, 2, 3]` | `cosm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `tanm`, batch `[2, 2, 3]` | `tanm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `sinhm`, batch `[2, 2, 3]` | `sinhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `coshm`, batch `[2, 2, 3]` | `coshm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |
| `tanhm`, batch `[2, 2, 3]` | `tanhm: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3` |

Note the square-error wording is `inner[0] = 2 not equal to inner[1] = 3`, **not** the `n = 2 not equal to m = 3` wording used by `schur`. The 1-D/0-D body is the shared `StackLayout` message (`linalg: expected at least 2 dimensions, got N : ndim >= inner_ndim`) and does not name the family. A batch of non-square slices is rejected with the same square message as a single slice. For the `[2, 2, 3]` RowMajor case the matrix axes are the trailing two (`2x3`); under ColMajor the matrix axes are the leading two, so the equivalent non-square ColMajor batch shape would be `[2, 3, 2]`.

## 4. Surprises and cautions for the writer

1. **Rotation `R` swaps trigonometric and hyperbolic functions.** `R = [[0, -1], [1, 0]]` has eigenvalues `±i`, so `sinm(R) = sinh(1) R`, `cosm(R) = cosh(1) I`, `tanm(R) = tanh(1) R`, `sinhm(R) = sin(1) R`, `coshm(R) = cos(1) I`, `tanhm(R) = tan(1) R`, while `expm(R) = cos(1) I + sin(1) R`. Do **not** write `sinm(R) = sin(1) R` or `cosm(R) = cos(1) I`; the printed values in §2 are the real output.
2. **Rotation values carry 1-ULP asymmetries in their printed last digits.** Examples: `expm(R)` prints `0.5403023058681397` while scalar `cos(1)` is `0.5403023058681398`; `cosm(R)` diagonal prints `1.543080634815244` and `1.5430806348152437`; `tanm(R)` off-diagonals print `-0.761594155955765` and `0.7615941559557651`. They are deterministic on this host (two runs identical) and within `2.22e-16` of the analytic closed form. Paste them verbatim from §2 if used; for a backend-independent example prefer the nilpotent `N` / complex nilpotent outputs, which are exact integers and `1+1i`.
3. **Complex `sinm` prints `0+-0i` for exact-zero imaginary parts.** The differential formula `-0.5i (expm(iA) - expm(-iA))` can produce a negative-zero imaginary part when the difference's real part is zero. The complex nilpotent output is `[[ 0+-0i 1+1i]\n [ 0+-0i 0+-0i]]` for `sinm`, while the other six families print `0+0i` for those zero entries. This is deterministic and asserted exactly; it is a `Display`/signed-zero artifact, not a numerical difference.
4. **`1 x 1` display spelling and value.** The single-entry prints are `[[ 1]]` / `[[ 0]]` for the integer results (no space before `]]`); `expm([[0.5]])` prints `[[ 1.6487212707001282]]`. The `1 x 1` result is the scalar function of the entry: exact at `0` for all seven; at `0.5` exact (residual `0.000e0`) for six families, while `tanhm` differs from scalar `tanh(0.5)` by one ULP (`5.551e-17`).
5. **Complex results keep the complex dtype; real inputs never produce complex results.** See §3.3. The output dtype is always the input dtype (real `f64` in -> `f64` out; `Complex<f64>` in -> `Complex<f64>` out).
6. **Tolerance wording.** `rt::allclose(..., Some(tol))` sets `rtol=tol` and leaves `atol=1e-8`; the tests use `Some(1e-12)` for shape-checked closeness plus explicit `max_abs_diff` bounds and pinned residual strings. The real hyperbolic difference `coshm^2 - sinhm^2 - I` on `G` has max abs residual `1.819e-12` because the values are ~80; `tanhm % coshm - sinhm` is `7.034e-13`. The tests bound the former by `1e-10` and the latter by `1e-12` (with `Some(1e-12)` allclose as the shape-checked guard).
7. **Refusal wording.** The square error is `<family>: matrix a must be square, got 2x3 : inner[0] = 2 not equal to inner[1] = 3`; the `<2`-dimension error is the shared `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` (or `got 0`). Do not copy `schur`'s `n = 2 not equal to m = 3` or a family-prefixed dimension message.
8. **`tanm`/`tanhm` singular-cosine error was not triggered by a probe input (probe-only observation, not pinned by the draft tests).** The module docs say a singular cosine raises through the LAPACK error mapping. Probing `tanm(diag(π/2, 0))` gave `Ok([[ 16331239353195370 0], [0 0]])` and `tanhm(diag(iπ/2, 0))` gave `Ok([[ 0+16331239353195370i 0+0i], [0+0i 0+0i]])`, because the cosine / hyperbolic cosine evaluates to ~`6.12e-17` rather than exactly zero, so the solve did not detect singularity. No test in the draft suite asserts a singular-cosine error; if the docstring mentions it, treat it as the LAPACK singular-matrix path, not something demonstrated by these inputs.
9. **Stack order semantics.** With the same three matrices (`N`, `0`, `2N`), a RowMajor device sees shape `[3, 2, 2]` with the matrix axes trailing, and a ColMajor device sees `[2, 2, 3]` with the matrix axes leading. The printed/asserted shapes and both full stack displays are in §2; each slice equals the same three matrices in both orders.
10. **Ownership differs from destructive families.** In-order mutable and owned inputs are **not** modified; outputs are always fresh. See §3.4. This matches the module docs' statement that the input is consumed as scratch only as far as the stack conversion goes and the output is always fresh.
11. **`_f` fallible forms.** `rt::linalg::<family>_f` exists for all seven and is exercised in the refusal tests; all valid-input tests use the panicking anchor `rt::linalg::<family>`.
12. **`DeviceFaer` does not compile these calls (verified with a throwaway compile probe, then removed).** Each call fails with `E0277`: the corresponding trait (`ExpmAPI`, `SinmAPI`, `CosmAPI`, `TanmAPI`, `SinhmAPI`, `CoshmAPI`, `TanhmAPI`) is not implemented for `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, Vec<usize>>`; the compiler lists the `DeviceOpenBLAS` impls as the available ones. Exact first error lines from the probe:

```text
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: ExpmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: SinmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: CosmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: TanmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: SinhmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: CoshmAPI<_>` is not satisfied
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, _>: TanhmAPI<_>` is not satisfied
= help: the trait `rstsr_linalg_traits::traits_def::ExpmAPI<_>` is not implemented for `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, Vec<usize>>`
```

`rstsr-linalg-traits/src/faer_impl/` has no module for any of these seven families. Source inspection also shows no CUDA/HIP linalg entries for them (the CUDA matches for `expm` are scalar `expm1` kernels, unrelated); the six CPU-BLAS devices (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate) each have `linalg_auto_impl/<family>.rs`. Therefore these are CPU-BLAS-device families, and all tests here run on `DeviceOpenBLAS`.
13. **Concurrent workspace state.** `git status --short` at finish also lists concurrent agents' `doc_draft` files (`funm.rs`, `logm.rs`, `sqrtm.rs`, `fractional_matrix_power.rs`) and modified `src/` documentation files (`faer_impl/mod.rs`, `lib.rs`, `prelude.rs`, `prelude_dev.rs`, `ref_impl_blas.rs`, `rstsr/src/docs/*`, `rstsr/tests/cheatsheet*`). Those are not this worker's changes. The seven family files are the only changes from this worker, and `tests/tmp_l3a.rs` is deleted.

## 5. Reproducibility notes

- The `tests/tmp_l3a.rs` target used for the run contained `#![cfg(feature = "faer")]` and one `#[path = "doc_draft/<family>.rs"] mod <family>;` line per family. It was deleted before finishing; the writer wires the seven modules into `tests/doc_draft.rs`.
- To reproduce: wire the seven modules into `tests/doc_draft.rs` and run the equivalent command with `--test doc_` filters, or recreate the temporary target; the exact command used is in §0.
- No `// output:` lines were added to the seven files; every displayed string is asserted in the tests themselves, and every block in §2–§3 was copied from the recorded `--nocapture` run (run twice with identical results).
- The seven files are self-contained (each defines its own `assert_allclose!`, `error_body!`, `assert_error_body!`, `assert_fact!`, and `max_abs_diff`/`max_abs_diff_c` helpers, mirroring `schur.rs`). They import only `rstsr::prelude::*`, `rstsr_core::prelude_dev::RSTSRError`, and `num::Complex`.

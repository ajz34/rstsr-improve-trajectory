# L1-SCOUT-D — code-comprehension report for `solve_general`, `solve_triangular`, `matrix_norm`, `vector_norm`

- Scope: the four user-facing families and their argument types `NormOrd`, `MatrixNormArgs`, `VectorNormArgs`, on every device that implements them.
- Checkout: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, policy commit `55147886` (per parent brief).
- Method: static reading only. No edit, build, test, format, or git command was run in `rstsr`; line numbers are 1-based and paths are relative to the `rstsr` checkout root.
- Reference checkouts read: NumPy `v2.5.2` (`~/Git-Others/numpy`), SciPy `dcd143708c` (`~/Git-Others/scipy`), Array API `2025.12` (`~/Git-Others/array-api`, commit `ff497ed8`), Netlib LAPACK `v3.12.1` (`~/Git-Others/lapack`, commit `6ec7f2bc4`).
- Transient working-tree files (`rstsr-linalg-traits/tests/tmp_l1*.rs`, `rstsr-linalg-traits/tests/doc_draft/`) were ignored and are not treated as evidence.
- "Derived" marks a conclusion reached by reading code paths but not covered by a test; "uncertain" marks a point not fully resolved.

## 0. Cross-cutting facts

### 0.1 Generated public surface

- The four families are macro-generated in three passes from `duplicate!` tables: trait, `_f` function, anchor function (`rstsr-linalg-traits/src/traits_def.rs:36–87`, `89–138`, `140–189`).
- `matrix_norm` rows: trait `:57`, `_f` `:112`, anchor `:163`; `solve_general`: `:66`, `:121`, `:172`; `solve_triangular`: `:68`, `:123`, `:174`; `vector_norm`: `:74`, `:129`, `:180`.
- The `docs` column is `[]` for all four in all three tables, so none of the traits, `_f` functions, or anchors receives a generated docstring.
- Only `eigh` and `eigvalsh` have docs rows (`rstsr-linalg-traits/src/traits_def.rs:44,46,99,101,150,152`); `rstsr-linalg-traits/src/docs/` contains only `eigh.md` and `eigvalsh.md`.
- The traits have the shape `pub trait LinalgAPI<Inp> { type Out; fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out { Self::func_f(self).rstsr_unwrap() } }` (`rstsr-linalg-traits/src/traits_def.rs:77–86`).
- Free functions are thin forwards: `pub fn func_f<Args, Inp>(args: Args) -> Result<<Args as LinalgAPI<Inp>>::Out>` (`:132–137`) and `pub fn func<...>(args: Args) -> <Args as LinalgAPI<Inp>>::Out` (`:183–188`).
- The suffix-less form panics on error through `rstsr_unwrap` (`rstsr-common/src/error.rs:107–123`); `_f` returns `Result` (`rstsr-linalg-traits/src/traits_def.rs:79`).
- Prelude exposure: `rt::linalg` re-exports `rstsr_linalg_traits::prelude::{rstsr_funcs, rstsr_structs, rstsr_traits}` (`rstsr/src/prelude.rs:173–177`; per-tier re-exports at `:3–6`, `:36–39`, `:132–135`).
- All four function names and the three types follow from `rstsr-linalg-traits/src/prelude.rs` (`:1–30` imports/exports).
- There is no alias named `solve` or `norm`; `solve_general` is not named `solve` (grep for `fn solve`/`fn norm` in `rstsr-linalg-traits/src/traits_def.rs` and `rstsr-core` finds nothing).
- Existing user-facing mentions: `rstsr/src/docs/cheatsheet_linalg.md:70–73` (solve rows) and `:88–89` (norm rows); `rstsr/src/docs/array_api_standard_extension.md:13,21,27,33–36` (marks `matrix_norm`, `solve`, `vector_norm` as Array-API extensions, and calls `solve_triangular` an RSTSR extension).

### 0.2 Device, feature, and dtype matrix

| Device | Availability of the four families | Scalar types (`T`) | Notes / citations |
| --- | --- | --- | --- |
| `DeviceFaer` | Always compiled when `rstsr-linalg-traits` is built with `faer`; no per-entry feature gate in code | any type satisfying the entry bounds; RSTSR-exposed ones are `f32`, `f64`, `Complex<f32>`, `Complex<f64>` (`ComplexField`, `NormReal`) | `rstsr-linalg-traits/src/lib.rs:1–13`; `faer` feature `rstsr-linalg-traits/Cargo.toml:28–29`; bounds `faer_impl/solve_general.rs:23–25`, `faer_impl/norm.rs:34–42,136–145` |
| Six CPU BLAS devices (`DeviceOpenBLAS`, `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`, `DeviceAccelerate`) | Per-backend `linalg_auto_impl` modules, gated by each crate's `linalg` feature | `f32`, `f64`, `Complex<f32>`, `Complex<f64>` via `LapackDriverAPI<T>` | `blas_impl/solve_general.rs:43–46`; `crates-device/rstsr-openblas/src/driver_impl/mod.rs:18–19`; `mkl` `:18–19`; `blis`/`aocl`/`kml`/`accelerate` `:14–15`; module lists at e.g. `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:23,30,32` |
| `DeviceCuda` | `linalg` module unconditional; CUDA crate depends on `rstsr-linalg-traits` unconditionally | `f32`, `f64`, `Complex<f32>`, `Complex<f64>` (`CudaBlasFloat`/`CublasTrsmScalar`/`CusolverScalar`) | `crates-device/rstsr-cuda/Cargo.toml:18`; bounds `crates-device/rstsr-cuda/src/linalg/func_impl/solve_general.rs:62–63`; `solve_triangular.rs:57`; `norm.rs:143–148` |
| `DeviceHip` | Reuses the CUDA linalg source through a directory symlink; same impl blocks under `rstsr-cuda` paths | same four | `crates-device/rstsr-hip/src/linalg -> ../../rstsr-cuda/src/linalg`; `DeviceHip` alias `crates-device/rstsr-hip/src/lib.rs:81`; `backend::{BACKEND,SOLVER}` switch at `crates-device/rstsr-cuda/src/backend.rs:9–14,64–69` |
| `DeviceCpuSerial` / `DeviceCpuNaive` | No `SolveGeneralAPI`/`SolveTriangularAPI`/`MatrixNormAPI`/`VectorNormAPI` impls (not in any `*_impl` module) | — | e.g. `rstsr-linalg-traits/src/blas_impl/solve_general.rs` targets `DeviceBLAS` only; `faer_impl` targets `DeviceFaer` only |

- Facade feature wiring: `linalg` feature adds `dep:rstsr-linalg-traits` and enables `rstsr-<cpu>?/linalg` for the six CPU BLAS crates (`rstsr/Cargo.toml:97–105`); it does not list CUDA/HIP because their `linalg` is unconditional.
- Facade `default` includes `faer`/`faer_as_default` but not `linalg` (`rstsr/Cargo.toml:39`), and `faer` enables `rstsr-linalg-traits?/faer` only when the optional crate is on (`:45`); so a default `rstsr` build does not expose `rt::linalg` until `linalg` is enabled.
- Recommended doc phrasing (derived): Faer is the default backend for linalg; CPU BLAS linalg needs both the device feature (e.g. `openblas`) and `linalg`; CUDA/HIP linalg needs `cuda`/`hip` plus `linalg` at the facade level.
- Each CPU backend's workspace dependency uses `default-features = false` (`Cargo.toml:63–70`), while the device crate defaults include `linalg` (e.g. `crates-device/rstsr-openblas/Cargo.toml:34`); enabling a facade device feature alone therefore does not turn its linalg impls on.
- CPU BLAS `linalg_auto_impl` files for these families are per-file symlinks to `rstsr-linalg-traits/src/blas_impl/` (verified: `crates-device/rstsr-openblas/src/linalg_auto_impl/solve_general.rs -> ../../../../rstsr-linalg-traits/src/blas_impl/solve_general.rs`; identical for `mkl`/`blis`/`aocl`/`kml`/`accelerate`).
- Dtype support summary: all devices support `f32`, `f64`, `c32`, `c64`; there is no `f16`/`bf16` or mixed-dtype support for these families, and no dtype-promotion logic (both `a` and `b` share the same `T`).

### 0.3 `NormOrd` semantics and accepted Rust forms

`NormOrd` definition (`rstsr-linalg-traits/src/traits_def.rs:1082–1097`): `#[derive(Debug, Clone, Copy, Default, PartialEq)]`; variants `None` (`#[default]`), `Fro`, `Nuc`, `P(f64)`, `Inf`, `NegInf`.

Resolution order in the kernels (matters for error precedence):

- `resolve_matrix` runs before the empty-input short-circuit and before the ndim check (`rstsr-linalg-traits/src/faer_impl/norm.rs:71–74`; `blas_impl/norm.rs:57–60`; CUDA `norm.rs:64–77`).
- `resolve_vector` runs before axes validation and before the empty short-circuit (`faer_impl/norm.rs:147–158`; `blas_impl/norm.rs:134–145`; CUDA `norm.rs:197–218`).
- `resolve_matrix` (`traits_def.rs:1102–1109`): `None -> Fro`; `Fro|Nuc|Inf|NegInf` pass through; `P(p)` passes only for `p == 1.0 || p == -1.0 || p == 2.0 || p == -2.0`; otherwise `InvalidValue("matrix_norm: invalid norm order {p} for a matrix")` (`:1107`).
- `resolve_vector` (`traits_def.rs:1113–1120`): `None -> P(2.0)`; every `P(_)` and `Inf`/`NegInf` passes; `Fro` and `Nuc` raise `InvalidValue` with messages `"vector_norm: 'fro' is not a vector norm order"` and `"vector_norm: 'nuc' is not a vector norm order"` (`:1117–1118`).
- The kernels' fallback `_` / final `else` arms repeat `InvalidValue("matrix_norm: invalid norm order")` without `{p}` (`blas_impl/norm.rs:105–106`; `faer_impl/norm.rs:120–121`; CUDA `:131–132`), and `InvalidValue("vector_norm: invalid norm order")`; these are unreachable after `resolve_*` (derived).
- `vector_norm` general-p path: `p == 2.0` -> `l2_norm`; `p == 1.0` -> sum of `|x|`; `p == 0.0` -> sum of `sign(|x|)` (count of nonzeros); otherwise `(sum |x|^p)^(1/p)` via `pow_f`; `TR::from_f64(p)`/`1.0/p` failure yields `InvalidValue("vector_norm: order {p} out of range")` (`faer_impl/norm.rs:174–199`; `blas_impl/norm.rs:161–185`; CUDA `:231–258`; `out_of_range` lines `faer_impl/norm.rs:189`, `blas_impl/norm.rs:176`, CUDA `:249`).
- `sign` on reals is −1/0/1 with `sign(0) = 0` and NaN→NaN, so `p = 0` counts nonzeros (comment `faer_impl/norm.rs:184`; `rstsr-core/src/device_cpu_serial/operators/op_binary_common.rs:346–355`; CUDA `crates-device/rstsr-cuda/src/operators.rs:877–881`).
- `±inf` orders: `Inf`/`NegInf` are handled by dedicated max/min branches (`faer_impl/norm.rs:175–176`; `blas_impl/norm.rs:162–163`); `f64::INFINITY`/`NEG_INFINITY` convert to those variants (`traits_def.rs:1162–1172`).
- `TryFrom<isize>` casts to `P(v as f64)` without validation (`traits_def.rs:1155–1160`).
- `TryFrom<f64>` maps exact `+inf`/`-inf` to `Inf`/`NegInf`, otherwise `P(v)` — including `f64::NAN`, which becomes `P(NaN)` (`traits_def.rs:1162–1172`).
- `TryFrom<&str>` accepts exactly `"fro"` and `"nuc"` (case-sensitive, no trimming, no `"f"`, no `"inf"`), else `InvalidValue("invalid norm order '{s}'")` (`traits_def.rs:1137–1146`); `FromStr` delegates (`:1148–1153`).
- `Empty`/`None` ord: `()`, `Option<()>` (both `None` and `Some(())`), and bare omission all resolve to `NormOrd::None` for both args structs (`traits_def.rs:1123–1135`, `1197–1223`).
- `bool` is accepted only as `keepdims` (with default order) via `TryFrom<bool>`, or as the second element of `(ord, bool)` (`traits_def.rs:1213–1218`, `1232–1237`, `1246–1251`).
- `MatrixNormArgs` is `#[derive(Debug, Clone, Copy, Default)]` with fields `ord`/`keepdims` (`traits_def.rs:1176–1180`); `VectorNormArgs` is `#[derive(Debug, Clone)]` with fields `ord`/`axes`/`keepdims` and manual `Default` (`traits_def.rs:1184–1195`).
- `MatrixNormArgs` conversions are exactly: `()`, `Option<()>`, `bool`, `NormOrd`, `(NormOrd, bool)`, and `X`/`(X, bool)` for `X ∈ {&str, isize, f64}` (`traits_def.rs:1222–1237`, `1255–1273`); plus `FromStr` (`:1323–1328`).
- `VectorNormArgs` conversions are exactly: the same default/`bool`/`NormOrd`/`(NormOrd, bool)` forms, `X`/`(X, bool)` for `X ∈ {&str, isize, f64}`, and `(X, AxesIndex<isize>)`/`(X, AxesIndex<isize>, bool)` for `X ∈ {NormOrd, &str, isize, f64}` (`traits_def.rs:1239–1251`, `1275–1321`); plus `FromStr` (`:1330–1335`).
- `FromStr` for `MatrixNormArgs`/`VectorNormArgs` only parses `"fro"`/`"nuc"` (through `try_from(str)`); `VectorNormArgs::from_str("fro")` succeeds at conversion and then fails in `resolve_vector` at call time (`traits_def.rs:1323–1335`, `1117`).

Accepted semantic orders vs Rust spellings (shared by all devices):

| Semantic order | Accepted ord/tuple spellings | `matrix_norm` | `vector_norm` |
| --- | --- | --- | --- |
| default | bare `matrix_norm(x)`/`vector_norm(x)`; `()`; `None` (`Option<()>`); `NormOrd::None`; `(None)` in args; `MatrixNormArgs::default()`/`VectorNormArgs::default()` | Fro (`traits_def.rs:1104`) | 2-norm (`:1115`) |
| Frobenius | `NormOrd::Fro`, `"fro"`, `("fro", bool)`, `(&str, AxesIndex...)` for vector | accepted; L2 over both matrix axes | rejected at resolve (`:1117`) |
| nuclear | `NormOrd::Nuc`, `"nuc"` | accepted; sum of singular values | rejected at resolve (`:1118`) |
| `+inf` | `NormOrd::Inf`, `f64::INFINITY`, `NormOrd::P(f64::INFINITY)` (enum only; see below) | `Inf`: max row sum; enum `P(inf)` rejected (`:1107`) | `Inf`/`P(inf)` both accepted; enum `P(inf)` takes the general-p path, not the `Inf` branch (derived) |
| `-inf` | `NormOrd::NegInf`, `f64::NEG_INFINITY`, `NormOrd::P(f64::NEG_INFINITY)` (enum only) | `NegInf`: min row sum; enum `P(-inf)` rejected | `NegInf`/`P(-inf)` accepted; enum `P(-inf)` takes general-p path (derived) |
| numeric `p` | `NormOrd::P(p)`, finite `f64`, `isize` (cast to f64); `(x, bool)` and vector axes tuples | only `p ∈ {1, -1, 2, -2}`; `P(1)` max column sum, `P(-1)` min column sum, `P(2)` largest singular value, `P(-2)` smallest singular value; anything else `InvalidValue` | any real `p`: `p=1` sum, `p=2` L2, `p=0` nonzero count, else `(sum|x|^p)^(1/p)`; `±inf` handled by enum `Inf`/`NegInf` only |
| keepdims only | `bool` as the whole second element (`matrix_norm((x, true))`, `vector_norm((x, true))`) | `keepdims=true`, default ord | same |
| keepdims with order | `(ord, bool)` for all scalar ord types | yes | yes |
| axes with order | `(ord, AxesIndex<isize>)`, `(ord, AxesIndex<isize>, bool)` for `ord ∈ {NormOrd, &str, isize, f64}` | no such forms | yes |
| string parse | `"fro".parse::<NormOrd>()` / `MatrixNormArgs` / `VectorNormArgs`; `"nuc"` | only those two strings | same conversion, then resolve |

Rust-type distinctions that must not be conflated in docs:

- `"fro"`/`"nuc"` are Rust `&str` converted through `TryFrom<&str>`; `"inf"`, `"Inf"`, `"-inf"`, `"f"`, `"FRO"` are invalid (`traits_def.rs:1140–1143`); numeric `±inf` must be passed as `f64::INFINITY`/`f64::NEG_INFINITY`, `NormOrd::Inf`/`NegInf`, or `P` via enum.
- There is no `From<f32>`/`From<i32>`/`From<usize>`/`From<String>` for either args struct; only `TryFrom` impls listed above.
- `(x, ())` and `(x, None)` mean default; `(x, Some(()))` also means default (derived from `TryFrom<Option<()>>`).
- There is no axes-only call form: `vector_norm((x, AxesIndex::Val(0)))` does not compile; `vector_norm((2, 0))` does not compile; the axes element must be `AxesIndex<isize>` in the `(ord, axes[, bool])` position (`traits_def.rs:1291–1321`).
- A bare integer literal as `ord` infers `isize` (`impl TryFrom<isize>`); a float literal infers `f64`; explicit `2u8`/`2i32`/`2usize`/`2f32` do not match.
- `NormOrd::P(f64::INFINITY)` is not equal to `NormOrd::Inf`: as an enum value it bypasses the `TryFrom<f64>` mapping; `resolve_matrix` rejects it (`traits_def.rs:1106–1107`) and `resolve_vector` treats it as a numeric `p` (`:1116`, then general-p path). Marked derived/uncertain for numerical outcome (see §9).
- `NormOrd::P(f64::NAN)` is accepted by `resolve_vector`, and by `resolve_matrix` it is rejected (`:1107`) because NaN matches none of ±1/±2 (derived).
- `FromStr` for `NormOrd` is the same two strings (`traits_def.rs:1148–1153`).
- `MatrixNormArgs::from_str` / `VectorNormArgs::from_str` only make sense for `"fro"`/`"nuc"`; do not document them as general order parsers.

### 0.4 `AxesIndex<isize>` for `vector_norm`

- `AxesIndex<T>` is an enum with `None`, `Val(T)`, `Vec(Vec<T>)` (`rstsr-common/src/axis_index.rs:4–9`).
- Conversions include `From<T>` (`:23`), `From<&T>` (`:29`), `From<Vec<T>>` (`:38`), `From<[T; N]>` (`:44`), reference forms (`:53,62,71`), `TryFrom<Option<T>>` (`:88–97`), cross-integer `TryFrom` (`:103–170`), and tuple `TryFrom<(F1..F10)>` (`:182–381`).
- `From<()>` for `AxesIndex<isize>` yields `Vec(vec![])` (empty axes), **not** `None` (`rstsr-common/src/axis_index.rs:81–86`); `AxesIndex::None` must be written explicitly to mean all axes.
- `vector_norm` treats `AxesIndex::None` as all axes for its empty-input shape computation (`faer_impl/norm.rs:150–152`), then passes it to the reduction, which special-cases `None` as a whole reduction (`rstsr-core/src/tensor/reduction.rs:603–611`; docs at `:168`).
- `Val`/`Vec` axes are validated with `normalize_axes_index(axes.clone(), ndim, false, true)` (sort = true, duplicates not allowed) (`faer_impl/norm.rs:155`; `blas_impl/norm.rs:142`; CUDA `:215`; impl `rstsr-common/src/axis_index.rs:390–423`).
- Negative axes are folded from the end; out-of-range returns `RSTSRError::AxisError { axis: original_isize, ndim }` (`rstsr-common/src/error.rs:351–365` for `rstsr_check_axis!`; variant at `:26–31`; `axis_index.rs:397–409`).
- Duplicate axes return `InvalidValue("Duplicate axes are not allowed.")` (`axis_index.rs:413–421`).
- Output axes are the remaining axes in ascending original order; `keepdims` reinserts size-1 dims at the reduced positions (`faer_impl/norm.rs:158–173` for empty; `rstsr-core/src/tensor/reduction.rs:557–575` for the keepdims layout).
- A `AxesIndex::Vec([])` (e.g. from `AxesIndex::from(())`) passes validation; the reduction then splits zero axes (`rstsr-common/src/layout/indexer.rs:465–487`) and effectively reduces nothing — derived behavior, not tested; do not document `()` as "all axes".
- The axes are always positions in the input's own shape; they do not follow the device's default memory order (vector norm is order-independent). Only `matrix_norm` uses the device-order pair.

### 0.5 Error and panic mechanics (applies to every item below)

- Error macros prepend `"<file>:<line>: Error::<Variant>"` and append `" : <message>"` to the payload string (`rstsr-common/src/error.rs:303–340`).
- Assert macros append the failing condition text after the message (`rstsr-common/src/error.rs:225–250` for `rstsr_assert_eq!`; similar for `rstsr_assert!`).
- `Display for Error` delegates to `Debug` (`rstsr-common/src/error.rs:90–92`); so `format!("{err}")` shows e.g. `InvalidValue("...")`.
- The suffix-less anchor calls `rstsr_unwrap`, which panics with `RSTSR Error: <Debug of inner>` and prints `RSTSR Backtrace` first when the `backtrace` feature is on (`rstsr-common/src/error.rs:107–123`); `backtrace` is a facade default (`rstsr/Cargo.toml:39,43`).
- `RSTSRError` is `#[non_exhaustive]` and has variants `ValueOutOfRange`, `InvalidValue`, `InvalidLayout`, `AxisError{axis,ndim}`, `IndexError`, `RuntimeError`, `DeviceMismatch`, `UnImplemented`, `MemoryError`, `TryFromIntError`, `Infallible`, `BuilderError`, `DeviceError`, `RayonError`, `ErrorCode(i32,String)`, `FaerError(String)`, `Miscellaneous` (`rstsr-common/src/error.rs:13–48`).
- For docs: state the variant and the user-visible message payload; callers needing recoverable errors must use the `_f` function (tests do this with `matrix_norm_f`, `vector_norm_f`, `solve_general_f`).
- `InvalidLayout` is used for shape/rank mismatches; `InvalidValue` for bad order/axis duplicates; `AxisError` for a single bad axis; `DeviceMismatch` for device checks; `FaerError` for faer SVD non-convergence; `UnImplemented` for unsupported requests (e.g. CUDA `gesdd` in SVD, not reached by norms since norms ask for `gesvd`).

### 0.6 Order dependence

- The device's default order is `FlagOrder::default()`: `RowMajor` unless the `col_major` feature is enabled (`rstsr-common/src/flags.rs:58–65`); `row_major`/`col_major` are mutually exclusive and checked at compile time (`rstsr-common/src/lib.rs:28–30`; `rstsr-core/Cargo.toml:48–49`).
- `FlagOrder` is re-exported with aliases `RowMajor`/`ColMajor` (`rstsr-common/src/flags.rs:78–80,300–301`).
- The doc comment on `FlagOrder` says the default depends on a feature `f_prefer` (`rstsr-common/src/flags.rs:32–36`), but the code checks `col_major`; this is a pre-existing doc/code mismatch worth flagging, not copying.
- Runtime override: `device.set_default_order(order)` is used by tests to exercise ColMajor without the compile-time feature (e.g. `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/norm.rs:84`; `test_faer_func/func_f64.rs:463–464`; CUDA test helper `device.set_default_order(ColMajor)` at `rstsr-blas-traits/.../solve_triangular.rs:70`).
- Under `RowMajor`, the "matrix axes" are the last two shape axes; under `ColMajor`, the first two; batch axes are the rest (`rstsr-linalg-traits/src/stack.rs:1–28`; `faer_impl/batch.rs:38–45`). This governs `solve_general`, `solve_triangular`, and `matrix_norm`.
- `matrix_norm` axis indices in code: RowMajor `(row_ax, col_ax, after_row, after_col, k_ax) = (-2, -1, -1, -1, -1)`, ColMajor `(0, 1, 0, 0, 0)` (`faer_impl/norm.rs:84–87`; `blas_impl/norm.rs:72–75`; CUDA `norm.rs:89–95`).
- `solve_general`/`solve_triangular` batch walk: same split rule (`faer_impl/batch.rs:38–45,364–386`; `rstsr-linalg-traits/src/stack.rs:19–26,196–212`); output shape is `batch ++ inner` under RowMajor and `inner ++ batch` under ColMajor (`stack.rs:29–34`; `faer_impl/batch.rs:190–202`).
- The three norm functions (matrix/vector) and `solve_*` do not take an explicit order argument; only the device default order applies.

## 1. `solve_general`

### 1.1 Call forms per device and impl blocks

Input is always a 2-tuple `(a, b)` (no args struct, no optional arguments). Rust type parameters: `A`/`B` are tensor kinds; `T` must be the same scalar type for both; `Ra`/`Rb` are storage kinds bounded by `DataAPI<Data = Raw>`, where `Raw = Vec<T>` for Faer and CPU BLAS and `CudaBuffer<T>` for CUDA/HIP.

| Device | Impl blocks (fresh output; in-place; extra) | Accepted `(a, b)` Rust forms | `Out` |
| --- | --- | --- | --- |
| `DeviceFaer` | `faer_impl/solve_general.rs:67–87` (fresh); `:90–112` (b mutable/owned); `:114–135` (**a mutable/owned, b borrowed → fresh**); `:137–160` (a and b mutable/owned) | fresh: `a ∈ {&TensorAny<Ra,..>, TensorView}`, `b ∈ {&TensorAny<Rb,..>, TensorView}`; in-place: `a ∈ {&TensorAny, TensorView}` & `b ∈ {TensorMut<'b>, Tensor}` (`:90–112`), `a ∈ {TensorMut/Tensor}`, `b ∈ {&TensorAny, TensorView}` fresh (`:114–135`), or both `a,b ∈ {TensorMut/Tensor}` (`:137–160`) | `Tensor<T, DeviceFaer, IxD>` for fresh; `TrB` for in-place |
| CPU BLAS (six) | `blas_impl/solve_general.rs:41–64` (fresh); `:66–90` (b mutable/owned, a borrowed); `:92–115` (a and b mutable/owned); **no a-mutable/b-borrowed block** | fresh: same four combos as faer; in-place: `a ∈ {&TensorAny, TensorView}`, `b ∈ {TensorMut/Tensor}` (`:66–90`); `a ∈ {TensorMut/Tensor}`, `b ∈ {TensorMut/Tensor}` (`:92–115`) | `Tensor<T, DeviceBLAS, IxD>` / `TrB` |
| CUDA and HIP | `crates-device/rstsr-cuda/src/linalg/func_impl/solve_general.rs:66–88` (fresh); `:90–113` (b mutable/owned); `:115–138` (a and b mutable/owned); **no a-mutable/b-borrowed block** | same as CPU BLAS | `Tensor<T, DeviceCuda, IxD>` / `TrB` (HIP uses the same code with `DeviceHip = DeviceCuda`) |

- The `&TensorAny<Ra, T, Dev, DA>` rows match references to *any* tensor kind whose storage implements `DataAPI<Data = Vec<T>>` (Faer/CPU) or `DataAPI<Data = CudaBuffer<T>>` (CUDA/HIP): owned, `DataRef` (`.view()`), `DataMut` (`.view_mut()`), `DataCow`, `DataArc`, `DataReference` (`rstsr-core/src/storage/data.rs:336,357,390,423,456,485`).
- Consequence: `solve_general((&a, &b))`, `(a.view(), b.view())`, `(a.view(), &b)`, `(a.view(), b.view_mut())`, `(a.view(), b_owned)`, `(a.view_mut(), b.view_mut())`, `(a_owned, b_owned)` all compile on every device.
- The faer-only form is `solve_general((a.view_mut(), b.view()))` or `(a_owned, b.view())` (a mutable/owned, b borrowed) → fresh output (`faer_impl/solve_general.rs:114–135`). On CPU BLAS/CUDA the same call does not match any impl; write `(&a.view_mut(), b.view())` (reference to the mutable view matches `&TensorAny<DataMut,..>`) or `(a.view(), b.view())`.
- `&mut Tensor` (a Rust mutable reference to a tensor) is not among the listed rows and will not coerce in this generic position; use `a.view_mut()` or `&a` (derived from the impl rows; not compiled in this scout).
- `a` is never overwritten: even in the `a` mutable/owned rows the impl only reads a view (`blas_impl/solve_general.rs:93–96`; `faer_impl/solve_general.rs:123–127`; CUDA `:117–120`).
- `b` owned (`Tensor`) or `TensorMut` appears in rows with `Out = TrB`; `b` borrowed (`&TensorAny`/`TensorView`) appears either in fresh-output blocks or in faer's `a`-mutable/b-borrowed block.
- No tensor types `TensorCow`/`TensorArc`/`TensorReference` appear by value in any row; pass them by reference (`&cow`, `&arc`) if they implement `DataAPI` (derived from rows plus `data.rs` impls).
- `a` and `b` must have the same device for CPU BLAS/CUDA/HIP; faer has no same-device check (see §1.5).
- `solve_general` is not the Array-API name `solve`; there is no `rt::linalg::solve` alias.

### 1.2 Ownership and scratch

- `a` is read-only at every public entry; no block writes it (`blas_impl/solve_general.rs:51–53,93–96`; `faer_impl/solve_general.rs:49–50,123–127`; CUDA `:69–71,117–120`).
- Immutable/borrowed `b`: the solution is freshly allocated; faer broadcasts `b` straight to the output shape when it must grow (`faer_impl/solve_general.rs:37–46`); BLAS/CUDA allocate zeros of the output shape and `assign` the broadcast `b` (`rstsr-linalg-traits/src/stack.rs:331–349`).
- Mutable/owned `b` with matching shape: in place when `b` is mutable and contiguous in the required order; otherwise a work buffer plus write-back (`rstsr-core/src/tensor/tensor_mutable.rs:212–247`; `:88–96`). `overwritable_convert`/`_with_order` behavior: immutable ref → owned copy; mutable with preferred order → `Mut` in place; else `ToBeCloned` work buffer (`:212–247`).
- BLAS/CUDA ordering of `b`: `overwritable_convert_with_order(b, order)` with `order = device.default_order()` (`stack.rs:351–353`); a mutable `b` stored in the other order therefore gets a work buffer + write-back.
- Faer ordering of `b`: `overwritable_convert(b)` uses `b`'s own preferred order (RowMajor→`c_prefer`, ColMajor→`f_prefer`), not the device default (`faer_impl/solve_general.rs:39`; `tensor_mutable.rs:212–247`).
- Faer in-place cannot grow: if `b` is non-ref (`TensorMut`/`Tensor`) and its shape differs from the solution shape, error `InvalidLayout("solve_general: an in-place solve needs the solution shape to equal b's shape")` (`faer_impl/solve_general.rs:40–46`); an immutable `b` broadcasts instead (`:42–43`).
- BLAS/CUDA in-place cannot grow the batch: mutable `b` whose batch differs from the broadcast batch → error `InvalidLayout("solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b")` (`stack.rs:351–361`); the shared test triggers this with a mutable singleton-batch `b` and batched `a`, expecting a panic (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_general.rs:91–96`).
- BLAS/CUDA immutable `b` never requires the batch to match: it allocates the broadcast solution (`stack.rs:331–349`).
- CPU BLAS GESV row-major scratch: the LAPACK driver transposes both `a` and `b` into column-major scratch buffers for `RowMajor`, then transposes both back on success (`rstsr-blas-traits/driver_impl/lapack/solve/gesv.rs:29–89`); therefore even an in-place row-major CPU solve allocates `a`+`b`-sized scratch (documented by the memory probe `crates-device/rstsr-openblas/tests/mem_probe_solve.rs:11–13`).
- CPU BLAS GESV ColMajor: operands are used in place through the driver; `overwritable_convert_with_order` may still copy `a` if its order is not ColMajor and may copy/write back `b` if not mutable/ColMajor.
- CUDA/HIP GESV has no single `?gesv`: it composes `cusolverDnXgetrf` + `cusolverDnXgetrs`; the row-major path packs both operands into tight column-major scratch and writes back (`crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:1–15,26–35`; builder doc `crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:1–12`).
- Faer works on strided views directly (`a_slice.into_faer()`, `b_slice.into_faer()` at `faer_impl/solve_general.rs:50–51`); faer's SVD internally allocates its own factors/workspace (outside RSTSR's ownership accounting; not measured here).
- Faer runs inside `with_parallel(&device, ...)`, pinning faer's global parallelism to the device pool (`faer_impl/solve_general.rs:33`; helper `faer_impl/batch.rs:14–25`).
- The `a` buffer is never returned; GESV factorizes a copy or the mutable buffer only internally (CPU: `overwritable_convert_with_order(a, order)` at `rstsr-blas-traits/src/lapack_solve/gesv.rs:41–46`; CUDA: same at `crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:76–83`).
- In the CUDA/HIP test, only `solve_triangular`'s allocation counts are asserted (`entries_own_what_the_cpu_result_owns`, `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:457`); no allocation-count assertion exists for `solve_general`.

### 1.3 Shapes, batch, RHS forms, outputs

- `a` must be square with rank ≥ 2; its matrix axes are the device-order pair; remaining axes are batch (`rstsr-linalg-traits/src/stack.rs:196–212`; `faer_impl/batch.rs:364–386`).
- `a` rank < 2 → `InvalidLayout("{op}: a must be at least 2-D, got {ndim_a}")` (`stack.rs:198`; `faer_impl/batch.rs:367`).
- `a` non-square → `InvalidLayout("{op}: a must be square, got {m}x{n}")` (`stack.rs:200–207`; `faer_impl/batch.rs:374`); the op string is `"solve_general"` (`faer_impl/solve_general.rs:30`; `blas_impl/solve_general.rs:26`).
- `a` and `b` batch dims broadcast with ordinary NumPy broadcasting; mismatch → `InvalidLayout` from `broadcast_shapes_f` (`stack.rs:210`; `faer_impl/batch.rs:384`; helper `rstsr-core/src/tensor/manipulation/broadcast.rs:111–127`; message `"Broadcasting failed."` at `rstsr-common/src/layout/broadcast.rs:70`).
- **Faer RHS rule**: `is_vec = (ndim_b == 1)` (`faer_impl/batch.rs:369–372`). A 1-D `b` of length `M` is a vector and may broadcast across any batched `a`; any `b` with rank ≥ 2 is a matrix stack `(..., M, K)` per device order (`batch.rs:373–383`). Output shape = broadcast batch ++ `[M]` (vector) or ++ `[M, K]` (matrix) under RowMajor; inner ++ batch under ColMajor (`batch.rs:190–202`, `out_shape` at `:195–198`).
- **CPU-BLAS/CUDA/HIP RHS rule**: `inner_ndim_b = ndim_b + 2 - ndim_a`; the vector form is `inner_ndim_b == 1`, the matrix form is `inner_ndim_b == 2` (`rstsr-linalg-traits/src/stack.rs:152–167`). Thus for `a` of rank `r ≥ 2`, `b` is a stack of vectors iff `ndim_b == r - 1` (e.g. 1-D `b` for 2-D `a`; `(B, M)` for 3-D `a`), and a stack of matrices iff `ndim_b == r`; any other rank errors (`stack.rs:156–161`). This is the NumPy < 2.0 relative-rank rule.
- Under the BLAS/CUDA vector rule, the `M` axis of `b` is the last axis of `b` under RowMajor and the **first** axis of `b` under ColMajor; the remaining axes of `b` are batch (`stack.rs:152–167` with `stack_split_shape` `:19–26`); e.g. RowMajor `a [2,5,5]` + `b [2,5]` → `x [2,5]`; ColMajor `a [5,5,2]` + `b [5,2]` → `x [5,2]`.
- Under the faer vector rule, `b` is always 1-D `[M]`; a `(B, M)` array on a batched `a` is treated as a matrix stack and must satisfy the matrix contract (first two axes under ColMajor, last two under RowMajor) — it is not the vector form (`faer_impl/batch.rs:369–383`).
- 1-D `b` with batched `a`: accepted on Faer (broadcasts to `[..., M]`; tested at `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:407–428`); rejected on BLAS/CUDA with `"solve_general: b must be (..., M, K) or (..., M) for a's rank, got b of rank 1 for a of rank 3"` (derived for rank 1; the 4-D+1-D message is tested at `rstsr-blas-traits/.../func_f64/solve_general.rs:98–104`).
- `b` rank 0 → `InvalidLayout("{op}: b must have at least 1 dimension")` (`stack.rs:154`; `faer_impl/batch.rs:368`).
- Vector length mismatch: Faer `"{op}: vector b length must match a, got {} vs {m}"` (`batch.rs:377`); BLAS/CUDA `"{op}: b's row dimension must match a, got {} vs {m}"` (`stack.rs:164`).
- Matrix row mismatch: both give `"{op}: b's row dimension must match a, got {bm} vs {m}"` (`batch.rs:381`; `stack.rs:164`).
- Output shape (all devices): broadcast of `batch_a` and `batch_b`, plus `[M]` (vector) or `[M, K]` (matrix), arranged `batch ++ inner` under RowMajor and `inner ++ batch` under ColMajor (`stack.rs:29–34,174–185`; `faer_impl/batch.rs:190–202`). Example: RowMajor `a [2,4,4]`, `b [1,4,2]` → `x [2,4,2]` (tested `func_f64.rs:491–529`).
- `b` is always the RHS and the solution replaces it in place when `b` is mutable/owned; `a x = b` (no transpose option).
- Dtype: `a` and `b` must have the same scalar `T`; no broadcasting of dtypes, no promotion.

### 1.4 Order-dependent defaults and conventions

- No per-call `order`, `uplo`, `trans`, or `assume_a`; only the device default order, which selects which axes of `a`/`b` are matrix axes and where the batch dims sit in outputs (`stack.rs:19–34`; `faer_impl/batch.rs:38–45`).
- RowMajor (default): `a` is `(..., M, M)`, matrix `b` is `(..., M, K)`, vector `b` is `(..., M)`, output is `(..., M)` / `(..., M, K)` (`rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_general.rs:35–105`; `test_faer_func/func_f64.rs:373–405`).
- ColMajor (feature `col_major` or `set_default_order(ColMajor)`): `a` is `(M, M, ...)`, matrix `b` is `(M, K, ...)`, output `(M, K, ...)` (`test_faer_func/func_f64.rs:462–489`; shared triangular test at `rstsr-blas-traits/.../func_f64/solve_triangular.rs:67–99`).
- For BLAS/CUDA the vector form under ColMajor is `b` with leading axis `M` (e.g. `[M, B]` for batched `a [M, M, B]`); this is derived from `split_rhs` + `stack_split_shape`, not covered by an existing `solve_general` ColMajor test.
- Default order is a compile-time feature (`col_major`) plus a runtime device setting; both select the same code path (device default order), so documentation can describe one rule with a "row-major default / column-major when configured" note.

### 1.5 Panics and errors (exact variants/lines)

All messages below are payloads; the macros prepend `"<file>:<line>: Error::<Variant>"` (§0.5). `solve_general` (suffix-less) panics on any `Err`; `solve_general_f` returns it.

| Trigger | Variant | Payload message | Citation |
| --- | --- | --- | --- |
| `a` rank < 2 | `InvalidLayout` | `"{op}: a must be at least 2-D, got {ndim_a}"` | `rstsr-linalg-traits/src/stack.rs:198`; `faer_impl/batch.rs:367` |
| `b` rank 0 | `InvalidLayout` | `"{op}: b must have at least 1 dimension"` | `stack.rs:154`; `faer_impl/batch.rs:368` |
| `b` rank neither `r` nor `r-1` (BLAS/CUDA/HIP only) | `InvalidLayout` | `"{op}: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"` | `stack.rs:156–161` |
| `a` not square | `InvalidLayout` | `"{op}: a must be square, got {m}x{n}"` | `stack.rs:200–207`; `faer_impl/batch.rs:374` |
| vector `b` length mismatch (faer) | `InvalidLayout` | `"{op}: vector b length must match a, got {} vs {m}"` | `faer_impl/batch.rs:377` |
| vector `b` length mismatch (BLAS/CUDA) | `InvalidLayout` | `"{op}: b's row dimension must match a, got {} vs {m}"` | `stack.rs:164` |
| matrix `b` row mismatch | `InvalidLayout` | `"{op}: b's row dimension must match a, got {bm} vs {m}"` | `faer_impl/batch.rs:381`; `stack.rs:164` |
| batch broadcast failure | `InvalidLayout` | `"Broadcasting failed."` | `rstsr-common/src/layout/broadcast.rs:70` |
| mutable `b` batch cannot grow (BLAS/CUDA/HIP) | `InvalidLayout` | `"solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` | `stack.rs:351–361` |
| mutable/non-ref `b` whose shape differs from the solution (faer) | `InvalidLayout` | `"solve_general: an in-place solve needs the solution shape to equal b's shape"` | `faer_impl/solve_general.rs:40–46` |
| `a` and `b` on different devices (BLAS/CUDA/HIP) | `DeviceMismatch` | `"solve: a and b are on different devices"` (plus condition suffix) | `stack.rs:327`; also `ref_impl_blas.rs:1882` |
| `a` and `b` on different devices (faer) | — | **no check**; faer has no `same_device` call for these two entries | absent from `faer_impl/solve_general.rs` / `faer_impl/solve_triangular.rs` / `faer_impl/batch.rs` |
| CPU LAPACK GESV info > 0 (singular U) | `InvalidValue` | `"Lapack GESV (info = {info})"` (info = 1-based pivot index) | `rstsr-blas-traits/src/lapack_solve/gesv.rs:76–77`; `map_lapack_info` at `rstsr-blas-traits/src/util/util_error.rs:15–35` |
| CPU LAPACK GESV info < 0 | `InvalidValue` | `"Lapack GESV: illegal argument in argument {n} (internal bug, please report)"` | `util_error.rs:15–35` |
| CPU LAPACK GESV info −1010/−1011 | `MemoryError` | `"Lapack GESV: workspace allocation failed"` | `rstsr-blas-traits/src/util/util_error.rs:20–22` |
| CPU GESV RowMajor lda/ldb too small (`info = -4/-7`) | `InvalidValue` | `"Lapack GESV: illegal argument in argument 4/7 (internal bug, please report)"` (builder already validates leading dims via `testify_ld`, so only internal-bug path) | driver `rstsr-blas-traits/driver_impl/lapack/solve/gesv.rs:34–42` |
| faer SVD non-convergence | `FaerError` | `"Faer SVD error: {e:?}"` (`SvdError::NoConvergence`) | `faer_impl/solve_general.rs:52`; `faer-0.24.4/src/linalg/svd/mod.rs:29–35` |
| CUDA/HIP singular `a` under `linalg_check_info` | `InvalidValue` | `"{BACKEND} linalg: Lapack GESV failed at slice {i} (info = {v})"` (`BACKEND` = `CUDA`/`HIP`; slice is 0-based batch index) | `crates-device/rstsr-cuda/src/linalg/info.rs:71–107` (message lines ~86–91); flags `rstsr-cuda/src/flags.rs:53–59,77`; `crates-device/rstsr-cuda/src/backend.rs:64–69` |
| CUDA/HIP singular `a` default policy | — (no `Err`) | failed slice's `a` and `b` buffers are NaN-filled; first failure recorded on the stream as routine `"Lapack GESV"` with its slice index | `crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:106–112`; `info.rs:71–107`; `linalg/poison.rs`/`flags.rs:53–59` (see §1.7) |
| CPU/CUDA empty `n == 0` | — | early return with an empty output, no error | CPU `lapack_solve/gesv.rs:49–52`; CUDA `lapack_solve/gesv.rs:86–89` |

- The `op` string is `"solve_general"` in both backends (`blas_impl/solve_general.rs:26`; `faer_impl/solve_general.rs:30`); the batch/rank messages printed by `stack.rs` use `op` except the in-place-growth message, which is hard-coded `"solve:"`.
- CUDA/HIP default singular policy is not an error: `solve_general_f` returns `Ok` with NaN-poisoned output for the failing slice; check `rstsr-cuda/src/flags.rs` (`linalg_check_info`) to make it raise; the slot index is 0-based (test `stacked_singular_gesv_reports_its_slot`, `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:1315`).
- CUDA GESV reports the info slot against both `a` and `b` outputs (`crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:109–112`), so both buffers are poisoned on failure; only `b` is exposed by the public call.
- HIP has no additional non-finite/singular guard for these families; its only pre-call non-finite test guard is for SYTRF/SYSV/LDL (`crates-device/rstsr-hip/tests/entry_develop/test_linalg_nonfinite.rs:1–10`).
- `nrhs == 0` (e.g. `b` shape `[M, 0]`): factor-only path; CPU GESV solves with `nrhs = 0` early-return semantics in LAPACK; CUDA `GESV` passes `nrhs = 0` and skips B; result `x` has zero columns; the CUDA/HIP entry test covers an empty RHS (`[3,0]`), `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:1417`.
- 0×0 systems (`a [0,0]`, `b [0,0]` or `[0,K]`) return empty results on all devices (CUDA entry test at `test_linalg_entries.rs:1417`; CPU driver early return `lapack_solve/gesv.rs:49–52`).

### 1.6 Device support and facade features

- All three device families (Faer, six CPU BLAS crates, CUDA, HIP) implement `solve_general`; `DeviceCpuSerial`/`DeviceCpuNaive` do not (no impls in `rstsr-linalg-traits/src/blas_impl` or `faer_impl` target them).
- Feature requirements: `rstsr-linalg-traits` must be enabled (facade `linalg`), plus `faer` for `DeviceFaer` (default) or a CPU BLAS device feature and `linalg`, or `cuda`/`hip` plus `linalg` (§0.2; `rstsr/Cargo.toml:39–45,97–105`).
- CUDA/HIP availability is runtime-dependent: the CUDA/HIP solver calls can fail with `UnImplemented`/`DeviceError` when cuSOLVER/hipSOLVER or the solver handshake is unavailable (e.g. `crate::backend::SOLVER_UNAVAILABLE`), but `solve_general` uses no `?gesv` specifically; it composes generic `Xgetrf`+`Xgetrs` (`crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:1–15`; `crates-device/rstsr-cuda/src/backend.rs:69–83`).
- HIP uses the same entry source and `DeviceHip = DeviceCuda`; `HIP` library names come from `backend.rs:9–14`; its driver implementations live in `crates-device/rstsr-hip/src/driver_impl/cusolver/solve/{xgetrf,xgetrs}.rs` (e.g. `xgetrf.rs:7,50`; `xgetrs.rs:1,51`).
- CUDA/HIP types supported: `f32`, `f64`, `c32`, `c64` (`CudaBlasFloat`, `CusolverScalar`; `crates-device/rstsr-cuda/src/linalg/func_impl/solve_general.rs:62–63`; `crates-device/rstsr-cuda/src/linalg/info.rs:1–30`).
- CPU BLAS types supported: `f32`, `f64`, `c32`, `c64` via `LapackDriverAPI<T>` (`crates-device/rstsr-openblas/src/driver_impl/mod.rs:18–19` and peers).
- Facade default does not include `linalg`; docs showing `rt::linalg::solve_general` must state the `linalg` feature (and `faer` default, or the chosen BLAS/CUDA/HIP feature).
- No `#[cfg(feature = ...)]` gates inside these four BLAS/CUDA files other than the crate/module-level feature that includes them; all impls are always present when the module compiles.

### 1.7 Numerical conventions

- Faer: builds full SVD of each square `a` (`faer_a.svd()`), then `Svd::solve_in_place` (`faer_impl/solve_general.rs:52–53`), i.e. `x = V S^{-1} U^H b` (`faer-0.24.4/src/linalg/solvers.rs:2594–2635`).
- Faer does not check rank or zero singular values: `recip(&real(&self.S()[i]))` divides by every singular value (`faer-0.24.4/src/linalg/solvers.rs:2619–2626`), so a singular or rank-deficient `a` yields `inf`/`NaN` entries silently; the public call returns `Ok`.
- Faer only reports an SVD algorithmic failure (`SvdError::NoConvergence`) as `FaerError("Faer SVD error: {e:?}")` (`faer_impl/solve_general.rs:52`; `faer-0.24.4/src/linalg/svd/mod.rs:29–35`).
- Faer computes full U/V (not `ComputeSvdVectors::No`; `faer_a.svd()`), so the cost is a full SVD rather than LU; the result for a well-conditioned matrix satisfies `a x = b` to SVD/back-substitution accuracy, which can differ in the last bits from LAPACK GESV; no condition-number estimate, equilibration, or refinement.
- CPU BLAS: LAPACK `?GESV` per 2-D slice (`rstsr-linalg-traits/src/ref_impl_blas.rs:1873–1888`; builder `rstsr-blas-traits/src/lapack_solve/gesv.rs:76–77`; driver `rstsr-blas-traits/driver_impl/lapack/solve/gesv.rs:29–89`).
- LAPACK `?GESV` = LU with partial pivoting and row interchanges (`A = P L U`) followed by `?GETRF` + `?GETRS` (`~/Git-Others/lapack/SRC/sgesv.f:40–46,166–172`).
- LAPACK singular semantics: `info > 0` with `U(i,i)` exactly zero, no solution computed (`~/Git-Others/lapack/SRC/sgesv.f:102–109`); RSTSR maps to `InvalidValue("Lapack GESV (info = k)")` (`rstsr-blas-traits/src/util/util_error.rs:15–35`; call `lapack_solve/gesv.rs:77`).
- CPU BLAS row-major handling transposes `a` and `b` into column-major scratch and back, then returns `info` (`rstsr-blas-traits/driver_impl/lapack/solve/gesv.rs:29–89`); on nonzero `info` the transposition-back is skipped and `map_lapack_info` raises before any output is returned (`:82–89`).
- CPU no `check_finite`; NaN/Inf are passed to LAPACK. Non-finite entries may yield `info = 0` with non-finite solution or `info > 0`; the exact LAPACK path is implementation-defined (uncertain; not tested).
- CUDA/HIP: no single `?gesv`; composes `cusolverDnXgetrf` then `cusolverDnXgetrs` (`cusolver` generic 64-bit API; `crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:1–15`; 2-D method lines `:60–108`), using the factorization's `info` as the caller's slot (`:8–12`).
- CUDA/HIP pivots are the generic API's `i64`, narrowed to the CPU's `i32` (`linalg_solve/gesv.rs:1–12`); the builder converts `ipiv` to 0-based (`crates-device/rstsr-cuda/src/linalg/lapack_solve/gesv.rs:114–115`, `linalg/pivots.rs`); CPU GESV also returns 0-based `ipiv` (`rstsr-blas-traits/src/lapack_solve/gesv.rs:79–80`).
- CUDA `Xgetrf` info: `AnyNonzero` rule (`linalg/info.rs:118–123`); positive info is a singular U; under the default flags the failed slice's `a` and `b` get NaN-filled and the first failure is recorded (`linalg/lapack_solve/gesv.rs:106–112`); under `linalg_check_info = true` it raises the `InvalidValue` message above (`linalg/info.rs:71–107`).
- CUDA/HIP compute policies: `GESV` factorization runs through the solver; `TRSM` (triangular) is routed through the BLAS-3 compute-rule gate (`test_linalg_policy.rs` covers the TRSM policy paths); for `solve_general` no compute-policy-specific behavior is documented in these entry files (uncertain; not tested).
- No equilibration/scaling/iterative refinement, no condition-number estimate, no rank decision, no `check_finite`, no `assume_a` structure detection.
- Complex support: Faer `ComplexField` covers `num::Complex<f32/f64>` (`faer-traits-0.24.0/src/lib.rs:2548`); CPU LAPACK `?GESV` covers `c32/c64`; CUDA/HIP `CusolverScalar` covers complex; `a` and `b` share `T`.
- Singularity handling summary: CPU → `Err(InvalidValue("Lapack GESV (info = k)"))`; CUDA/HIP → `Ok` with poisoned slice by default, `Err(InvalidValue(...))` under `linalg_check_info`; Faer → `Ok` with inf/NaN solution (no detection).

### 1.8 Reference counterparts and provable differences

| Reference | Signature / behavior | Provable differences from RSTSR `solve_general` |
| --- | --- | --- |
| NumPy `np.linalg.solve(a, b)` | `numpy/linalg/_linalg.py:375`; b is a vector only if `b.ndim == 1` (`:455`), otherwise matrix stack; `_assert_stacked_square` (`:449`); uses `_gesv` (`:410`); singular → `LinAlgError`; batch axes always leading; matrix axes always last two | RSTSR BLAS/CUDA use the relative-rank rule instead of `b.ndim == 1` (`stack.rs:152–167`) and reject 1-D b with batched a; RSTSR ColMajor uses first-two axes (`stack.rs:19–26`); RSTSR has no `LinAlgError` equivalent but per-device singular behavior above; RSTSR allows no dtype promotion (`a` and `b` share `T`); NumPy accepts int dtype by casting (`_linalg.py:2750–2752` in `norm` only; `solve` uses `_commonType`); RSTSR requires floating/complex scalars (`T: BlasFloat`/`ComplexField`/`CudaBlasFloat`) |
| SciPy `scipy.linalg.solve` | `scipy/linalg/_basic.py:61–62`; `assume_a=None` auto-detects structure (`'gen'` → LU); `transposed=False`; `lower=False`; `overwrite_a/b=False`; `check_finite=True`; batch dims leading (`:90–92`); 1-D b treated as column and returned 1-D (`:228–231,267–268`, doc `:136`); empty inputs return empty (`:240–245`); singular/ill-conditioned reported through `_batched_linalg._solve` + `_format_emit_errors_warnings` (`:260–265`, helpers `:30–60`, `LinAlgError` `:45`, `LinAlgWarning` `:55`) | RSTSR has no structure detection (only general `?GESV`; separate `solve_symmetric`); no `transposed`/`overwrite_*`/`check_finite`; in-place is expressed by mutable `b`; RSTSR batches follow device order (leading under RowMajor; trailing under ColMajor); no warning for ill-conditioned matrices; RSTSR `faer` does not raise on singular, and CPU error text is not SciPy's |
| Array API `solve(x1, x2, /)` | `src/array_api_stubs/_2025_12/linalg.py:707–737`; x2 `(M,)` equals `(..., M, 1)`; x2 `(..., M, K)`; batch broadcast; invertibility check implementation-defined (`:720–721`); full-rank requirement (`:727–728`); no kwargs | RSTSR `solve_general` matches RowMajor faer behavior for 1-D/2-D+ b, but BLAS/CUDA RHS rule accepts the extra relative-rank vector form and rejects 1-D b with batched a; RSTSR ColMajor axes differ; RSTSR has no dtype promotion; RSTSR supports only f32/f64/c32/c64; singular behavior is backend-specific |
| Netlib LAPACK | `?GESV`: LU with partial pivoting; `info > 0` = `U(i,i)` exactly zero (`~/Git-Others/lapack/SRC/sgesv.f:40–46,102–109`) | RSTSR CPU matches via `map_lapack_info`; RSTSR CUDA/HIP decomposes `?GESV` into `Xgetrf`+`Xgetrs` (`crates-device/rstsr-cuda/src/driver_impl/cusolver/solve/gesv.rs:1–15`); RSTSR faer does not use LU/GESV at all |

### 1.9 Existing tests

- `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs`:
  - `test_solve_general` (`:248–262`): 1024×1024 `a`, 1024×512 `b`; fresh fingerprint `-1951.253447757597`; in-place via `(a.view_mut(), b.view_mut())` mutates `b`, same fingerprint.
  - `test_solve_general_for_vec` (`:264–278`): 1-D `b`, fingerprint `-9.120066438800688`; in-place.
  - `test_solve_general_nd` (`:373–405`): RowMajor stack `[2,4,4]`, `[2,4,2]`; fresh `[2,4,2]`; per-slot fingerprints; in-place via `(a_nd.view(), b_mut.view_mut())`.
  - `test_solve_general_vec_nd` (`:407–428`): 1-D `b` broadcasts into batched `a` → `x [2,4]` (faer-only behavior).
  - `test_solve_general_nd_colmajor` (`:462–489`): ColMajor stack `[4,4,2]` / `[4,2,2]` → `x [4,2,2]`; slots distinct.
  - `test_solve_general_broadcast` (`:491–529`): RowMajor; `b` singleton batch broadcasts up; unbatched `a` broadcasts into batched `b`; in-place mutable `b`; slot fingerprints.
- `rstsr-linalg-traits/tests/test_faer_func/func_c64.rs`: `test_solve_general` (`:168–182`, complex fingerprint `(404.1900761036138, -258.5602505551204)`), `test_solve_general_for_vec` (`:184–198`, fingerprint `(-15.070310793269726, -1.987917054716041)`).
- Shared BLAS/CUDA/HIP body `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_general.rs` (symlinked into CPU/CUDA/HIP test crates):
  - `test_solve_general` (`:3–17`): 1024×1024 / 1024×512; fingerprint `-1951.253447757597`; in-place via `(a.view_mut(), b.view_mut())`.
  - `test_solve_general_for_vec` (`:19–33`): 1-D `b`; fingerprint `-9.120066438800688`; in-place.
  - `test_solve_general_nd` (`:35–105`): RowMajor stack `[2,5,5]` / `[2,5,3]`; fresh `x`; per-slot parity + residual; singleton-batch broadcast; **batched vector `b [2,5]` → `x [2,5]`** (`:72–80`); in-place mutable `b` (`:82–89`); mutable singleton `b` cannot grow → panic (`:91–96`); 4-D `a` + 1-D `b` → `Err` message contains `"b must be (..., M, K) or (..., M) for a's rank"` (`:98–104`).
- Shared complex body `.../func_c64/solve_general.rs`: `test_solve_general` (`:4–18`, fingerprint `(404.1900761036138, -258.5602505551204)`), `test_solve_general_for_vec` (`:20–34`, fingerprint `(-15.070310793269726, -1.987917054716041)`); identical to the faer c64 goldens.
- CUDA/HIP dedicated entries (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs`, shared with HIP):
  - `stacked_singular_gesv_reports_its_slot` (`:1315`): 3-slot stack, slot 1 singular; `solve_general_f` returns `Ok` under default policy; poison record has routine `"Lapack GESV"`, slice 1; failed slot is NaN; good slots equal `b / diag`; both orders.
  - `empty_systems_take_the_early_returns` (`:1417`): 0×0 system `x [0,0]`; empty batch `[0,3,3]`+`[0,3,1]` → `[0,3,1]`; `[2,0]` empty batch; `[3,0]` empty RHS; no poison.
  - `entries_own_what_the_cpu_result_owns` (`:457`): allocation trace only for `solve_triangular` (see §2.9).
- `rstsr/tests/cheatsheet_linalg.rs`: `solve_general_residual` (`:126`): `(&a, &b)` 2×2 residual check (faer, requires `linalg`).
- `crates-device/rstsr-openblas/tests/mem_probe_solve.rs` (ignored RSS probes): documents/measures allocation behavior for batched in-place `solve_general` RowMajor (`:11–13`, `:107–146`) and ColMajor (`:148–199`), plus a 2-D control (`:201–222`).
- `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/{cho_solve,lu_solve}.rs` and `func_c64/` use `solve_general` as an oracle in `cho_solve`/`lu_solve` shared tests (models at `crates-device/rstsr-openblas/tests/linalg_func/func_f64/mod.rs:64–68`).

### 1.10 Uncertainties and derived-only points

- Faer singular/near-singular numerical output: derived from faer `recip` (no rank check); exact `inf` vs `NaN` pattern depends on `U^H b` and singular value; not tested.
- CPU `?GESV` on matrices containing NaN/Inf: exact `info` outcome implementation-dependent; not tested.
- CUDA/HIP GESV behavior on NaN/Inf: info may be nonzero under some driver versions; not tested for this family.
- CUDA/HIP `solve_general` compute-policy effects (TF32/emulation) and workspace policy: not investigated; only TRSM policy tests exist in `test_linalg_policy.rs`.
- Faer device-mismatch behavior is unchecked; what happens if a `DeviceFaer` tensor is paired with another host device's tensor (both raw `Vec`) is untested.
- `&mut Tensor` non-acceptance and `TensorCow`/`TensorArc` by-reference acceptance are derived from the impl-row list, not compiled here.
- The in-place-growth error payload says "batch" but the check is batch equality on the converted `b`; whether it can trigger for non-batch growth (e.g. vector width mismatch) is covered by earlier shape checks (derived).
- Whether `solve_general` with `nrhs == 0` and singular `a` still reports singular (CPU GESV calls LAPACK with nrhs=0; LAPACK may factor and report info; CUDA `GESV` calls `Xgetrf` and reports info) — derived from code, not tested for this family.
- `solve_general` on `DeviceFaer` with `b` non-contiguous mutable: `overwritable_convert` path → work buffer + write-back (derived from `tensor_mutable.rs`; no faer test for non-contiguous mutable `b`).
- The shared f64 `solve_general` ColMajor stack is not tested; only faer has `test_solve_general_nd_colmajor`.

## 2. `solve_triangular`

### 2.1 Call forms per device and impl blocks

Input is `(a, b)` or `(a, b, uplo)`; the `uplo` forms are implemented in two layers: full-arg impls over `(TrA, TrB, Option<FlagUpLo>)`, and sub-arg impls mapping `(a,b,uplo)` (`uplo: FlagUpLo`) → `(a,b,Some(uplo))` and `(a,b)` → `(a,b,None)`.

| Device | Impl blocks (fresh; b mut; extra; both mut; sub-args) | Accepted Rust forms |
| --- | --- | --- |
| `DeviceFaer` | fresh `faer_impl/solve_triangular.rs:74–95`; b mut `:97–119`; **a mut/owned + b borrowed → fresh** `:121–142`; both mut/owned `:144–160`; sub-args `:163–183` (impl `:170`) | fresh `(a ∈ {&TensorAny, TensorView}, b ∈ {&TensorAny, TensorView}, Option<FlagUpLo>)`; b mut `(a ∈ {&TensorAny, TensorView}, b ∈ {TensorMut/Tensor}, Option<FlagUpLo>)`; a mut/b borrowed `(a ∈ {TensorMut/Tensor}, b ∈ {&TensorAny, TensorView}, Option<FlagUpLo>)`; both owned `(a,b ∈ {TensorMut/Tensor}, Option<FlagUpLo>)`; also `(a,b)` and `(a,b,FlagUpLo)` |
| CPU BLAS | fresh `blas_impl/solve_triangular.rs:43–64`; b mut `:68–90`; both mut/owned `:116–131`; **no a-mut/b-borrowed block**; sub-args `:91–106` (impl `:96`) | same as faer minus the a-mut/b-borrowed block |
| CUDA/HIP | fresh `crates-device/rstsr-cuda/src/linalg/func_impl/solve_triangular.rs:49–70`; b mut `:73–92`; both mut/owned `:120–135`; **no a-mut/b-borrowed block**; sub-args `:95–110` (impl `:100`) | same as CPU BLAS |

- The `uplo` argument is `FlagUpLo` (`Upper`/`Lower`), or an `Option<FlagUpLo>` (`None`/`Some(...)`): the full-arg impls take `Option<FlagUpLo>`, so `(a, b, None)`, `(a, b, Some(Lower))`, and `(a, b, Lower)` all compile; `(a, b, Lower)` goes through the sub-args impl (`blas_impl/solve_triangular.rs:91–106`; `faer_impl/solve_triangular.rs:163–183`; CUDA `:95–110`).
- `(a, b)` (no third element) is the sub-args form mapping to `None` (`internal_tuple = (a, b, None)`); the eventual default is order-dependent (see §2.4).
- As with `solve_general`, `&TensorAny` rows accept references to any storage backing `Vec<T>`/`CudaBuffer<T>`; the faer-only forms are `a` mutable/owned with `b` borrowed: `(a.view_mut(), b.view())`, `(a_owned, b.view())`, and their 3-arg versions `(a_owned, b.view(), Lower)` / `(a_owned, b.view(), None)` — the 2-arg forms route through the sub-args impl `(TrA,TrB) -> (a,b,None)` into faer block 3 (`faer_impl/solve_triangular.rs:121–142,163–183`). On CPU BLAS/CUDA/HIP none of these rows exists, so `(a.view_mut(), b.view())` and `(a_owned, b.view())` do not compile there; `(&a.view_mut(), b.view())` and `(a.view(), b.view())` do.
- `&mut Tensor` is not listed; use `a.view_mut()` or `&a` (derived).
- There is no `trans`, `diag`, `side`, or `alpha` argument; the kernel always solves `a x = b` with the non-transposed matrix, left side, non-unit diagonal, scale 1 (`TRSM` defaults at `rstsr-blas-traits/src/blas3/trsm.rs:34–42`; CUDA `crates-device/rstsr-cuda/src/linalg/blas3/trsm.rs:65–73`; faer calls the non-transposed triangular solve directly `faer_impl/solve_triangular.rs:57–58`).
- No structure detection (`solve_symmetric` is separate) and no lower/upper boolean; `uplo` is the `FlagUpLo` enum or its omission.

### 2.2 Ownership and scratch

- `a` is always read-only (`a.view()` / `to_dyn()`; `blas_impl/solve_triangular.rs:54–55`; `faer_impl/solve_triangular.rs:123–127`); in the faer `a`-mutable row only its view is read.
- `b` follows the same ownership rule as `solve_general`: owned or in-place when mutable; fresh allocation for borrowed `b` (`blas_impl/solve_triangular.rs:16–31`; `faer_impl/solve_triangular.rs:38–52`).
- `solve_stack_f` (BLAS/CUDA) and `map_stack_slices_inplace` (faer) map each slice; for immutable `b` the output is freshly allocated and filled from the broadcast `b`; for mutable `b` it is converted (`stack.rs:289–306`, `311–373`; `faer_impl/solve_triangular.rs:38–52`).
- Faer in-place cannot grow: non-ref `b` with shape ≠ solution → `InvalidLayout("solve_triangular: an in-place solve needs the solution shape to equal b's shape")` (`faer_impl/solve_triangular.rs:40–51`).
- BLAS/CUDA in-place cannot grow batch: same `stack.rs:351–361` message as `solve_general` (`"solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"`).
- TRSM builder: `a` is a read-only `TensorView`; `b` is converted with `overwritable_convert_with_order(b, ColMajor)` in `internal_run` (`rstsr-blas-traits/src/blas3/trsm.rs:106–147`); the RowMajor branch revisits `b` as `into_reverse_axes()` (a view; no copy) and `a` through `flip_trans` which is a no-copy transpose for non-Hermitian calls (`trsm.rs:76–103`; `rstsr-core/src/tensor/manipulation/flip_trans.rs:1–58`).
- `solve_triangular` therefore is "fully in place" for a row-major mutable contiguous `b` on CPU: the memory probe reports only BLAS-internal workspace (`crates-device/rstsr-openblas/tests/mem_probe_solve.rs:11–12,61–99`); CUDA entry test asserts 0 extra buffers for mutable `b` and 1 fresh buffer for read-only `b` (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:457`).
- Empty `b` short-circuits before operand transposition: `TRSM::run` sends `m==0||n==0` straight to `internal_run` with `order=ColMajor` (`blas3/trsm.rs:59–64`), where the empty branch returns `overwritable_convert_with_order(b, ColMajor)` (`:127–130`); test coverage of zero-size views is `crates-device/rstsr-openblas/tests/zero_size/blas3.rs:8–58` (issue #161 cases).
- `a` is not copied for row-major/column-major operands in the normal path (`flip_trans` non-Hermitian branch returns reversed-axes views, `flip_trans.rs:34–56`), but off-order or non-contiguous `a` may be viewed with reversed axes (still no copy) — derived.
- Faer calls `solve_lower_triangular_in_place` / `solve_upper_triangular_in_place` on the slice views with `faer_par` from the device pool (`faer_impl/solve_triangular.rs:53–60`); no faer-side RSTSR buffer.
- CUDA/HIP TRSM is a `cublas<t>trsm` call after the builder flips layout to column-major; the driver tier requires `ColMajor` (`crates-device/rstsr-cuda/src/driver_impl/cublas/blas3/trsm.rs:166–196`); no leading-dimension/copy beyond compute-rule workspaces.

### 2.3 Shapes, batch, RHS forms, outputs

- `a` rank ≥ 2 and square; matrix axes are the device-order pair; batch dims broadcast with `b` (`stack.rs:196–212`; `faer_impl/batch.rs:364–386`).
- RHS rule, vector/matrix ranks, row/length checks, batch broadcast, and output-shape rules are identical to `solve_general`; only the op string differs (`"solve_triangular"`, `blas_impl/solve_triangular.rs:26`; `faer_impl/solve_triangular.rs:36`) and the message set uses that op string.
- Same faer vs BLAS/CUDA RHS-rule split as §1.3: faer vector iff `b.ndim == 1` (`faer_impl/batch.rs:369–372`); BLAS/CUDA vector iff `ndim_b == ndim_a - 1` (`stack.rs:152–167`).
- Same "ColMajor vector form has `M` as the leading axis of `b`" consequence for the BLAS/CUDA rule (derived; shared test `test_solve_triangular_nd_col_major` only exercises matrix `b`).
- Batch broadcast and output shape: same as §1.3 (`stack.rs:29–34,174–185`; `faer_impl/batch.rs:190–202`).
- `a` is used only through the selected triangle (`uplo`); the other triangle is ignored by TRSM/faer's triangular solve (derived from BLAS `?TRSM` semantics and the non-transposed faer call; not asserted in RSTSR tests, but note the faer/shared tests pass a full dense matrix as `a` and only the chosen triangle is mathematically meaningful).
- `uplo` is resolved per call; `None` uses order-dependent default (§2.4). The `FlagUpLo` passed in the third position overrides the default.
- No batching-specific restriction beyond the RHS rank rule and in-place growth restriction.

### 2.4 Order-dependent defaults and conventions

- `uplo` default: `RowMajor => Lower`, `ColMajor => Upper` — on every device:
  - faer: `faer_impl/solve_triangular.rs:32–35`;
  - CPU BLAS: `TRSM::run` default `blas3/trsm.rs:54–57` (reached via `ref_impl_solve_triangular_f` `ref_impl_blas.rs:1924–1939`);
  - CUDA/HIP: `crates-device/rstsr-cuda/src/linalg/blas3/trsm.rs:74–79`.
- This is a significant divergence from SciPy (where `lower=False`, i.e. upper, is the default regardless of layout; `scipy/linalg/_basic.py:315–316`) and from a "lower is default" intuition; docs must state "default depends on the device order".
- The tests rely on the RowMajor default being Lower: `test_solve_triangular` calls `(b.view(), a.view())` with no `uplo` and compares to the Lower result (`rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:280–296`; shared `.../func_f64/solve_triangular.rs:4–17`).
- Matrix axes and batch positions follow the device order exactly as in §1.4; the `a` and `b` layout conventions change together under ColMajor (`test_solve_triangular_nd_col_major`, `.../func_f64/solve_triangular.rs:67–99`).
- Only the selected triangle is read; the other entries are not validated (no check that the unused triangle is zero or that the selected diagonal is nonzero).

### 2.5 Panics and errors (exact variants/lines)

`solve_triangular` shares the solve-plan errors of §1.5 with `op = "solve_triangular"` (`blas_impl/solve_triangular.rs:26`; `faer_impl/solve_triangular.rs:36`), plus:

| Trigger | Variant | Payload message | Citation |
| --- | --- | --- | --- |
| `a` rank < 2 | `InvalidLayout` | `"solve_triangular: a must be at least 2-D, got {ndim_a}"` | `stack.rs:198`; `faer_impl/batch.rs:367` |
| `b` rank 0 | `InvalidLayout` | `"solve_triangular: b must have at least 1 dimension"` | `stack.rs:154`; `batch.rs:368` |
| `b` rank not `r`/`r-1` (BLAS/CUDA) | `InvalidLayout` | `"solve_triangular: b must be (..., M, K) or (..., M) for a's rank, got b of rank {ndim_b} for a of rank {ndim_a}"` | `stack.rs:156–161` |
| `a` non-square | `InvalidLayout` | `"solve_triangular: a must be square, got {m}x{n}"` | `stack.rs:200–207`; `batch.rs:374` |
| vector `b` length mismatch (faer) | `InvalidLayout` | `"solve_triangular: vector b length must match a, got {} vs {m}"` | `faer_impl/batch.rs:377` |
| `b` row mismatch (all) | `InvalidLayout` | `"solve_triangular: b's row dimension must match a, got {} vs {m}"` | `stack.rs:164`; `batch.rs:381` |
| batch broadcast failure | `InvalidLayout` | `"Broadcasting failed."` | `rstsr-common/src/layout/broadcast.rs:70` |
| mutable `b` batch cannot grow (BLAS/CUDA) | `InvalidLayout` | `"solve: in-place solve cannot grow b's batch to the broadcast shape; pass an immutable b"` | `stack.rs:351–361` |
| non-ref `b` shape ≠ solution (faer) | `InvalidLayout` | `"solve_triangular: an in-place solve needs the solution shape to equal b's shape"` | `faer_impl/solve_triangular.rs:40–51` |
| `a`/`b` different devices (BLAS/CUDA) | `DeviceMismatch` | `"solve: a and b are on different devices"` | `stack.rs:327`; `ref_impl_blas.rs:1934` |
| `a`/`b` different devices (faer) | — | **no check** | absent from `faer_impl/solve_triangular.rs` |
| TRSM internal `a` not square / wrong shape | `InvalidLayout` | assert on `a.shape() == [m, m]` (Left); `testify_ld` failures | `trsm.rs:121–126,135`; public entry already validates via solve plan |
| TRSM `order` not `Some(ColMajor)` | `RuntimeError` | internal invariant; not user-reachable through the public entry | `trsm.rs:109–110` |
| TRSM `uplo` None | `InvalidValue` | `"uplo in internal_run should not be None"`; not user-reachable (defaults are resolved in `run`) | `trsm.rs:114–115` |
| singular diagonal | — | **no error on any device**; division by zero yields `inf`/`NaN` (or library-specific values) | no info path in `?TRSM` (`~/Git-Others/lapack/BLAS/SRC/strsm.f:228–248`); CUDA test `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:268` asserts `Ok` and no poison; faer API returns `()` (`faer-0.24.4/src/linalg/triangular_solve.rs:249–265`) |
| CUDA/HIP compute-policy exhaustion (TRSM) | `UnImplemented` | message names every attempted rule and suggests `ComputePolicy::Effective`/workspace policy | `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_policy.rs:331–380`; builder docs `crates-device/rstsr-cuda/src/linalg/blas3/trsm.rs:1–8` |
| `a` and `b` flags/layout unrepresentable | `RuntimeError` | `testify_ld` / assertion failures (internal-guard class) | `trsm.rs:109–145` |

- `solve_triangular`'s suffix-less form panics on any of these errors; `solve_triangular_f` returns them.
- Singular triangular systems are **not** an error on any RSTSR device; contrast SciPy's `trtrs` info>0 → `LinAlgError("singular matrix: resolution failed at diagonal {info-1}")` (`~/Git-Others/scipy/scipy/linalg/_basic.py:386–404`).

### 2.6 Device support and facade features

- Same device set as `solve_general`: Faer (default), six CPU BLAS crates (with `linalg`), CUDA, HIP; not `DeviceCpuSerial`/`DeviceCpuNaive` (§0.2).
- Feature requirements identical to §1.6 (`linalg` plus `faer`/CPU device or `cuda`/`hip`).
- CPU BLAS: `?TRSM` needs only BLAS-3 (not LAPACK); the impls still require `LapackDriverAPI<T>` through the `T: BlasFloat` bound (`blas_impl/solve_triangular.rs:43–47`), so the same f32/f64/c32/c64 restriction applies.
- CUDA/HIP: `CublasTrsmScalar` for f32/f64/c32/c64; TRSM is routed through the BLAS-3 compute rule gate and workspace policy (`crates-device/rstsr-cuda/src/linalg/blas3/trsm.rs:1–8`; `driver_impl/cublas/blas3/trsm.rs:206–215`); `test_linalg_policy.rs` exercises f32/f64/c32/c64 TRSM, reduced TF32, emulation, and exhaustion (`:263–380`).
- CUDA `entries_serve_f32_and_c32` (`test_linalg_entries.rs:161`) covers f32/c32 `cho` and `solve_triangular` only (not `solve_general`/norms); shared f64/c64 test bodies cover both `solve_general` and `solve_triangular`.

### 2.7 Numerical conventions

- CPU BLAS: `?TRSM` via the `TRSM` builder (`ref_impl_solve_triangular_f`, `rstsr-linalg-traits/src/ref_impl_blas.rs:1924–1939`; builder `rstsr-blas-traits/src/blas3/trsm.rs:51–147`); side Left, trans NoTrans, diag NonUnit, alpha 1 (`trsm.rs:34–42`); the row-major path flips to an equivalent column-major triangular system by transposing both operands (`trsm.rs:89–103`); no `info` is returned by BLAS TRSM (`~/Git-Others/lapack/BLAS/SRC/strsm.f:228–248`).
- CPU BLAS TRSM does not check the diagonal: a zero diagonal produces division by zero in the kernel (`inf`/`NaN` or backend-dependent result; no RSTSR error).
- Faer: `solve_lower_triangular_in_place` / `solve_upper_triangular_in_place` (`faer_impl/solve_triangular.rs:57–58`); the routine assumes the selected triangle only and has no error return; zero diagonal yields division by zero silently (`faer-0.24.4/src/linalg/triangular_solve.rs:249–265` and call sites; the 2×2 base case divides by `l11` without a zero check, `:35–51`).
- CUDA/HIP: `cublas<t>trsm` (`crates-device/rstsr-cuda/src/driver_impl/cublas/blas3/trsm.rs:120–159`), no singular detection, no host-side diagonal validation.
- All devices assume `a`'s selected triangle is the intended factor; the unused triangle is not checked; no unit-diagonal variant is exposed through `solve_triangular` (the lower-level `TRSM` builder supports `diag`, not the public `solve_triangular` entry — `rstsr-blas-traits/src/blas3/trsm.rs:42`, but the public entry never passes it).
- No equilibration/refinement/condition estimation; no finite check; complex supported on all devices.
- Row-major vs column-major does not change the mathematical operation for a given logical matrix, but the default triangle flips (Lower under RowMajor, Upper under ColMajor), so omitting `uplo` changes the result; tests must pass `uplo` explicitly when testing specific triangles under an explicit device order or rely on the documented default.
- CUDA/HIP TRSM with reduced compute policies (e.g. TF32) changes accuracy; default policy behavior follows the BLAS-3 gate (`test_linalg_policy.rs:263–330`); for standard f64/c64 default paths accuracy is full.

### 2.8 Reference counterparts and provable differences

| Reference | Signature / behavior | Provable differences from RSTSR `solve_triangular` |
| --- | --- | --- |
| SciPy `scipy.linalg.solve_triangular` | `scipy/linalg/_basic.py:293`; `trans ∈ {0,1,2,'N','T','C'}`; `lower=False` (upper by default, `:315–316`); `unit_diagonal`; `overwrite_b`; `check_finite=True`; 2-D only (`:366–367`); 1-D or 2-D `b`; uses `?TRTRS` (`:390`); singular info>0 → `LinAlgError` (`:402`); empty `b` returns empty (`:371–378`) | RSTSR adds batching/stack and broadcast, has no `trans`/`unit_diagonal`/`check_finite`/`overwrite_b`; in-place via mutable `b`; no singular detection; default triangle depends on device order (RowMajor → Lower, ColMajor → Upper) rather than always Upper; RSTSR uses `?TRSM` (CPU) / cuBLAS `trsm` / faer triangular solve rather than `?TRTRS`; RSTSR supports batching while SciPy's public `solve_triangular` is 2-D only |
| Array API 2025.12 | **No `solve_triangular`** in the standard or the linalg extension (`~/Git-Others/array-api/spec/2025.12/extensions/linear_algebra_functions.rst:96–118`; `src/array_api_stubs/_2025_12/linalg.py` has no such function; not in `__all__`) | Do not claim Array-API parity for `solve_triangular`; it is an RSTSR extension (existing doc already says so at `rstsr/src/docs/array_api_standard_extension.md:33–36`) |
| NumPy | No `solve_triangular` in `numpy.linalg` (only `solve`, `inv`, `lstsq`, etc.) | Same as above; no NumPy counterpart |
| Netlib BLAS `?TRSM` | `BLAS/SRC/strsm.f:228–248` only validates arguments; no singular info; quick return for zero dimensions | RSTSR CPU matches; singular diagonal is silent (no error) |

### 2.9 Existing tests

- Shared body `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_triangular.rs` (symlinked into CPU/CUDA/HIP):
  - `test_solve_triangular` (`:3–17`): 1024×512 RHS `a`, 1024×1024 `b`; default call `(b.view(), a.view())` → fingerprint `-2.6133848012216587`; `(b.view(), a.view_mut(), Upper)` overwrites `a` → fingerprint `5.112256818100785` (this also documents the default `uplo` behavior: default is Lower on RowMajor devices).
  - `test_solve_triangular_nd` (`:19–64`): RowMajor, `[2,5,5]` lower-triangular stack, `[2,5,2]` RHS; fresh `x [2,5,2]`; per-slot residual; in-place via `(a.view(), b.view_mut())`.
  - `test_solve_triangular_nd_col_major` (`:66–99`): sets `ColMajor`, `a [5,5,2].f()`, `b [5,2,2].f()`; `x [5,2,2]`; per-slot residual over `a.i((..,..,k))`.
- Shared complex body `.../func_c64/solve_triangular.rs:4–17`: `test_solve_triangular`, default fingerprint `(-8.433708003916948, 20.578272827017052)`; `Upper` in place `(0.1778922244846507, 11.42463765128442)`; identical to faer c64.
- Faer tests `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs`:
  - `test_solve_triangular` (`:280–294`): same goldens `-2.6133848012216587` and `5.112256818100785`.
  - `test_solve_triangular_nd` (`:430–460`): RowMajor lower-triangular stack, fresh and in-place; per-slot comparisons.
  - `test_solve_triangular_broadcast` (`:531–560`): singleton-batch `b` broadcast up, unbatched `a` broadcast into batched `b`, in-place mutable `b`.
  - `func_c64.rs` `test_solve_triangular` (`:200–214`): complex fingerprints `(-8.433708003916948, 20.578272827017052)` default and `(0.1778922244846507, 11.42463765128442)` for `Upper` in place.
- CUDA/HIP dedicated:
  - `solve_entries_are_silent_on_a_singular_factor` (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:268`): 3×3 lower with a zero diagonal; `solve_triangular_f` returns `Ok`, no poison.
  - `entries_own_what_the_cpu_result_owns` (`:457`): read-only `b` allocates one fresh buffer; mutable `b` is in place (0 extra buffers) for `solve_triangular`.
  - `empty_systems_take_the_early_returns` (`:1417`): zero-size triangular cases.
  - Policy tests: `trsm_default_and_pedantic_solve_every_dtype`, `trsm_reduced_tf32_fits_f32_and_c32_only`, `trsm_emulated_follows_capability`, `trsm_exhaustion_names_every_rule`, `trsm_effective_appended_rescues_emulated` (`test_linalg_policy.rs:263–380`).
  - f32/c32 entry: `entries_serve_f32_and_c32` (`test_linalg_entries.rs:161`).
- `crates-device/rstsr-openblas/tests/zero_size/blas3.rs:8–58`: issue #161 zero-size TRSM cases (`trsm_issue_161_static_f_reversed`, `trsm_issue_161_dynamic_row_major_empty`, `trsm_issue_161_empty_view`, `trsm_zero_rows`).
- `rstsr/tests/cheatsheet_linalg.rs:135` `solve_triangular_residual`: `(&a, &b, Lower)` 2×2 residual (faer).
- Memory probe `crates-device/rstsr-openblas/tests/mem_probe_solve.rs:61–99`: batched in-place `solve_triangular` (row-major).

### 2.10 Uncertainties and derived-only points

- Behavior with a zero/near-zero diagonal is device/library-defined (`inf` vs `NaN` patterns); only "returns Ok and poisons nothing" is tested on CUDA; CPU/faer not tested on singular factors.
- Faer triangle default default is documented in code, and tests rely on it under RowMajor; no faer test exercises the ColMajor default `Upper` for `solve_triangular`.
- BLAS/CUDA vector form under ColMajor (`b [M, B]`) is derived from `split_rhs`, not tested for `solve_triangular`.
- `a` non-contiguous/off-order behavior (views/flip) is derived from `flip_trans`; only strided/off-order `matrix_norm` and `vector_norm` have dedicated layout tests.
- `(a, b)` and `(a, b, uplo)` with `a` mutable/owned and `b` borrowed are available on Faer only (block 3 `faer_impl/solve_triangular.rs:121–142`; the 2-arg form reaches it through sub-args `:163–183`); on CPU BLAS/CUDA/HIP no block has a mutable/owned `TrA` with a borrowed `TrB`, so those forms do not compile there (derived from impl rows).
- `solve_triangular((&a, &b))` on 2-D inputs is accepted (TrA `&TensorAny`, TrB `&TensorAny`, sub-args → `(a,b,None)`) and uses the device-order default triangle.
- Whether an explicit `Some(Lower)` third element matches an `Option<FlagUpLo>` row and not a sub-args row is resolved by Rust coherence (each `(TrA,TrB,Option<FlagUpLo>)` direct impl; `Some(Lower)` is `Option<FlagUpLo>`); derived, not compiled here.

## 3. `matrix_norm`

### 3.1 Call forms per device and impl blocks

`matrix_norm` takes a single tensor or `(tensor, args)` where `args: TryInto<MatrixNormArgs>`; there is no axes argument and no multiple-tensor form.

| Device | Single-tensor impl rows (`Tr`) | `(Tr, A)` impl | Output `type Out` |
| --- | --- | --- | --- |
| `DeviceFaer` | `faer_impl/norm.rs:207–229` (impl `:207`): `&TensorAny<R,T,DeviceFaer,D>`, `TensorView<'_,T,DeviceFaer,D>`, `Tensor<T,DeviceFaer,D>`; `R: DataAPI<Data=Vec<T>>` | `faer_impl/norm.rs:232–253` (impl `:232`); `A: TryInto<MatrixNormArgs>`, `A::Error: Into<Error>` | `Tensor<TR, DeviceFaer, IxD>` with `TR = T::Real`/`NormReal` (`:207–215,232–240`) |
| CPU BLAS | `blas_impl/norm.rs:194–210` (impl `:194`): same three tensor kinds | `blas_impl/norm.rs:212–232` (impl `:212`) | `Tensor<T::Real, DeviceBLAS, IxD>` (`:194–202`) |
| CUDA/HIP | `crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:141–158` (impl `:141`): same three kinds; `R: DataAPI<Data=CudaBuffer<T>>` | CUDA `norm.rs:160–180` (impl `:160`) | `Tensor<T::Real, DeviceCuda, IxD>` (`:141–151`) |

- Input tensor forms: `&x` (reference to an owned/mutable/cow/arc/view tensor; matches `&TensorAny<DataOwned,...>`/`DataMut`/`DataRef`/... via `DataAPI`), `x.view()` (`TensorView`), and owned `x` (`Tensor`); no `TensorMut` by value row, and no in-place form.
- Single-argument call (`matrix_norm(&a)`, `matrix_norm(a.view())`, `matrix_norm(a)`) uses `MatrixNormArgs::default()` → Fro (`NormOrd::None` → `Fro`), `keepdims = false` (`traits_def.rs:1176–1180`, `1104`; impls call the kernel with `NormOrd::None, false`, e.g. `blas_impl/norm.rs:205`).
- `(x, args)` uses `args.try_into()` then the kernel (`blas_impl/norm.rs:212–232`; `faer_impl/norm.rs:232–253`; CUDA `:160–180`); conversion errors are `InvalidValue` from the `TryFrom` impls (§0.3).
- Accepted `A` forms are the full `MatrixNormArgs` conversion matrix in §0.3: `NormOrd`, `&str`, `isize`, `f64`, `()`, `Option<()>`, `bool`, `(ord, bool)` for the scalar ord types, and `MatrixNormArgs` itself; `FromStr` accepts `"fro"`/`"nuc"`.
- `(x, true)`/`(x, false)` are keepdims-only forms; `(x, ("fro", true))`, `(x, (2, true))`, `(x, (1.0, true))` are keepdims-with-order forms (shared test `test_norm_overloads` at `rstsr-blas-traits/.../func_f64/norm.rs:335–372` covers `("fro", true)`, `true`, `MatrixNormArgs::default()`, `2.0`, `1`, `inf`, `&a`).
- `AxesIndex` is not an argument to `matrix_norm`; no `(x, axes)` / `(x, ord, axes)` forms exist.
- `matrix_norm((x, ()))` and `matrix_norm((x, None))` are default arguments (derived from `TryFrom<()>/<Option<()>>`; not in tests).
- Calling `matrix_norm(&x)` where `x` is `TensorMut` or `&mut Tensor` reference? `&TensorMut` matches the `&TensorAny<DataMut>` row; `&mut Tensor` is a Rust mutable reference and does not match any row (derived). The norm never modifies its input.

### 3.2 Ownership and scratch

- All three impls take a read-only view (`self.view().to_dyn()` / `a.view().to_dyn()`), so the input is never modified (`blas_impl/norm.rs:204–205,223–224`; `faer_impl/norm.rs:221–222,250–251`; CUDA `:170–173`).
- Output is always newly allocated (`Tensor<T::Real, Device, IxD>`); for an empty input the allocated output is zeros (`blas_impl/norm.rs:65–69`; `faer_impl/norm.rs:79–81`; CUDA `:82–87`).
- Fro/1/±inf and general reductions: no copy of `x` except `abs_f` for non-Fro orders (Fro uses `l2_norm_with_args_f` directly, comment `blas_impl/norm.rs:79–80`); allocations are the abs copy plus reduction output(s).
- SVD orders (`nuc`, `2`, `-2`): CPU/CUDA call `blas_impl_svdvals_f(a.into())`, which copies the whole contiguous stack into one working tensor through `overwritable_convert_with_order` before per-slice SVD (`rstsr-linalg-traits/src/blas_impl/svdvals.rs:16–40`; CUDA counterpart `crates-device/rstsr-cuda/src/linalg/func_impl/svdvals.rs:21–48`); faer calls `faer_impl_svdvals_f(a)` on the view (`faer_impl/norm.rs:93,112,114`; `faer_impl/svdvals.rs:1–40`), leaving any gather/workspace to faer's SVD.
- CUDA/HIP norm materializes strided-in-both-orders inputs before reduction: `to_contig_f(&a, device.default_order())` and keeps the owned buffer (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:69–75,190–196`); comment says so.
- Faer matrix_norm runs reductions inside `with_parallel(&device, ...)` (`faer_impl/norm.rs:89`; helper `faer_impl/batch.rs:14–25`), pinning faer's global parallelism to the device pool.
- `keepdims` reshapes the reduced tensor via `into_shape_f` (`blas_impl/norm.rs:110–115`; `faer_impl/norm.rs:122–127`; CUDA `:127–132`).
- No memory/ownership guarantees are asserted for norms in the CUDA entry tests (no allocation-count assertion for norm); the only memory-probe test in scope is for solves.

### 3.3 Shapes, batch, outputs, keepdims

- Input rank ≥ 2; batch shape = all non-matrix axes; matrix axes = last two (RowMajor) or first two (ColMajor) (`rstsr-linalg-traits/src/stack.rs:19–26`; `faer_impl/batch.rs:38–45`; kernels `blas_impl/norm.rs:60`; `faer_impl/norm.rs:74`; CUDA `:77`).
- Rank < 2 → `InvalidLayout("linalg: expected at least 2 dimensions, got {ndim}")` from `stack_split_shape`/`batch_and_matrix_shape` (`stack.rs:21`; `faer_impl/batch.rs:42`); shared test asserts `matrix_norm_f(v1.view()).is_err()` for 1-D (`rstsr-blas-traits/.../func_f64/norm.rs:366–367`).
- Order of validation: `resolve_matrix` runs first, so an invalid order on a 1-D or empty input reports the order error, not the rank/empty result (derived from call order `blas_impl/norm.rs:57–60`; `faer_impl/norm.rs:71–74`; CUDA `:64–77`).
- `keepdims = false`: output shape = batch shape (matrix axes removed) (`blas_impl/norm.rs:111–113`; `faer_impl/norm.rs:123–125`; CUDA `:128–130`).
- `keepdims = true`: output shape = batch ++ `[1,1]` under RowMajor; `[1,1]` ++ batch under ColMajor (`matrix_out_shape`: `blas_impl/norm.rs:32–38`; `faer_impl/norm.rs:47–53`; CUDA `:32–38`). Example: `matrix_norm((stacked [2,2,2], ("nuc", true)))` → `[2,1,1]` RowMajor (`rstsr-blas-traits/.../func_f64/norm.rs:80–81`).
- Empty input definition: `m == 0 || n == 0 || batch_shape.contains(&0)` → zeros with the output shape (`blas_impl/norm.rs:65–69`; `faer_impl/norm.rs:79–81`; CUDA `:82–87`). This includes empty batches (`batch_shape` contains 0): output retains the zero batch dimension (`[0]` etc.); tested shared `test_norm_empty` (`rstsr-blas-traits/.../func_f64/norm.rs:305–334`) and CUDA `empty_systems_take_the_early_returns`.
- For non-empty matrices, all orders produce finite values except where data is NaN/Inf; no rank truncation and no `rcond` for `nuc`/`±2`: SVD returns singular values in nonincreasing order; `nuc` sums all `k = min(m,n)` singular values; `2` takes the first; `-2` takes the last (`blas_impl/norm.rs:91–103`; `faer_impl/norm.rs:93–115`; CUDA `:98–121`; singular value order from SVD routines: CPU `?GESDD` returns nonnegative nonincreasing; CUDA `?GESVD` same; faer docs `faer-0.24.4/src/linalg/solvers.rs` svd doc at `:369–372`).
- Rectangular matrices are accepted; for `m ≠ n` all listed orders are still defined as above; no square check anywhere in the norm kernels (`blas_impl/norm.rs:60–108`; `faer_impl/norm.rs:74–120`).
- Batch broadcast does not apply (single input); no rank-0 output for non-empty input except when all axes are matrix axes and `keepdims=false` (2-D input → 0-D scalar output; shared tests call `.to_scalar()`).
- No support for `x` with ndim >? (any ndim ≥ 2; batch may be arbitrarily many axes).

### 3.4 Order-dependent defaults and conventions

- Default order for `matrix_norm(x)` is Frobenius on every device (`NormOrd::None → Fro`, `traits_def.rs:1104`), regardless of device order.
- Matrix axes depend on the device default order: last two under RowMajor, first two under ColMajor (`blas_impl/norm.rs:72–75`; `faer_impl/norm.rs:84–87`; CUDA `:89–95`); output batch organization and `keepdims` singleton placement follow that order (`matrix_out_shape`, above).
- Under `ColMajor`, a 2-D input has matrix axes `(0,1)` so the result is the same as RowMajor for the same logical matrix; a stacked input has matrix axes leading, so the values differ from a RowMajor read of the same buffer (`test_matrix_norm_nd_colmajor`, `.../func_f64/norm.rs:82–104`).
- There is no per-call order or axis argument; axes are fixed to the device-order matrix pair — unlike NumPy's `norm(x, axis=...)` and Array API's `matrix_norm` (which always use the last two axes).
- No `fro`/`nuc`/`±inf`/`±1`/`±2` defaults other than `None → Fro`; `MatrixNormArgs::default()` = `{ord: NormOrd::None, keepdims: false}` (`traits_def.rs:1176–1180`, derive Default on `NormOrd` at `:1082`).

### 3.5 Panics and errors (exact variants/lines)

- Order conversion/resolution errors:
  - unknown string → `InvalidValue("invalid norm order '{s}'")` (`traits_def.rs:1143`); tests assert `matrix_norm_f((a, "nofro"))` is err (`.../func_f64/norm.rs:32`).
  - numeric `p` not in ±1/±2 → `InvalidValue("matrix_norm: invalid norm order {p} for a matrix")` (`traits_def.rs:1107`); tests assert `matrix_norm_f((a, 0))` and `(a, 3)` are err (`.../func_f64/norm.rs:30–31`).
  - `NormOrd` enum `P(±inf)` or `P(NaN)` → same message via `resolve_matrix` (derived).
- Rank error: `InvalidLayout("linalg: expected at least 2 dimensions, got {ndim}")` (`stack.rs:21`; `faer_impl/batch.rs:42`); tested only as `.is_err()` (`.../func_f64/norm.rs:366–367`).
- SVD failure:
  - CPU: `?GESDD` info via `map_lapack_info(info, "Lapack GESDD")` (`rstsr-blas-traits/src/lapack_svd/gesdd.rs:115`; helper `util_error.rs:15–35`); info>0 → `InvalidValue("Lapack GESDD (info = k)")`; info<0 → `InvalidValue("Lapack GESDD: illegal argument in argument {n} (internal bug, please report)")`.
  - CPU GESDD with NaN: LAPACK documents info = -4 for NaN (`~/Git-Others/lapack/SRC/sgesdd.f:189`); through `map_lapack_info` this becomes the "illegal argument in argument 4 (internal bug...)" message (derived; not tested).
  - CUDA/HIP: `?GESVD` with `InfoRule::AnyNonzero` (`crates-device/rstsr-cuda/src/linalg/lapack_svd/gesvd.rs:150,173–178`); default flags → failed output `s` NaN-filled + failure recorded (routine `"Lapack GESVD"`); under `linalg_check_info` → `InvalidValue("{BACKEND} linalg: Lapack GESVD failed at slice {i} (info = {v})")` (`linalg/info.rs:71–107`); `s` is the only output for norms because `compute_uv = false` (`ref_impl_blas.rs` CUDA `:818–846`).
  - Faer: `faer_impl_svdvals_f` maps a faer SVD error to `FaerError("Faer SVD singular values error: {e:?}")` (`rstsr-linalg-traits/src/faer_impl/svdvals.rs:14–17`; helper called from `faer_impl/norm.rs:93,112,114`).
  - The CPU/CUDA SVD helpers operate per slice; the first failing slice's error is returned from `blas_impl_svdvals_f` (CPU raising) / recorded+poisoned (CUDA default). For matrix_norm, slicing loops are inside `map_stack_slices`-style code in `svdvals.rs` (CPU `:16–40`; CUDA `:21–48`).
- Empty matrix with invalid order: `resolve_matrix` runs first → order error (derived).
- `matrix_norm` has no panic other than the suffix-less anchor panicking on the above errors; no panic paths on valid inputs.
- CUDA/HIP norm has no singular-value failure test; SVD failure path for norms is not directly tested (the SVD entry tests cover `gesvd` info policy more generally).

### 3.6 Device support and facade features

- Supported on Faer, six CPU BLAS devices (`linalg` feature), CUDA, HIP; not `DeviceCpuSerial`/`DeviceCpuNaive` (§0.2).
- Feature requirements as in §0.2/§1.6.
- CPU BLAS matrix_norm `nuc`/`±2` requires LAPACK `?GESDD` (not only BLAS), while other orders are reductions; all require `LapackDriverAPI<T>` via the shared `T: BlasFloat` bound (`blas_impl/norm.rs:194–202,212–220`).
- CUDA/HIP SVD orders require `DeviceCuda: CusolverGesvdDriverAPI<T>`; the impl block carries this bound for both single-tensor and `(Tr,A)` forms (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:143–148,162–168`); the single-tensor form has this bound even though its default order is Fro, because the helper covers all orders (derived).
- CUDA/HIP scalar support: `T: CudaBlasFloat`, `T::Real: CudaBlasFloat + ReduceAcc + num::Float` (`norm.rs:143–146,162–165,269–272,287–290`); CUDA `CudaBlasFloat` covers f32/f64/c32/c64 (`crates-device/rstsr-cuda/src/dtype.rs:276–279`).
- Faer scalar support: `T: ComplexField<Real=TR> + ExtNum<AbsOut=TR> + ComplexFloat<Real=TR> + FromPrimitive + ...`, `TR: NormReal + DTypePromoteAPI<TR, Res=TR>` (`faer_impl/norm.rs:136–145`; matrix norm analogous at `:55–65`); `NormReal` boundary at `:34–42`. RSTSR-exposed types are f32/f64/c32/c64.
- Output real type: `T::Real`; complex inputs produce real outputs (e.g. `c64` → `f64`); no dtype promotion/isolation beyond `T::Real` (`blas_impl/norm.rs:194–202`; `faer_impl/norm.rs:207–215`; CUDA `:141–151`).

### 3.7 Numerical conventions

- Order definitions (all devices, RowMajor axis naming; under ColMajor `row_ax=0`, `col_ax=1`):
  - Fro: `sqrt(sum |a_ij|^2)` over both matrix axes; uses the L2 reduction directly (`blas_impl/norm.rs:79–80`; `faer_impl/norm.rs:92`; CUDA `:97`).
  - Nuc: `sum_i sigma_i` (`blas_impl/norm.rs:81`; `faer_impl/norm.rs:93`; CUDA `:98`).
  - `2`: largest singular value (`max` over singular values) (`blas_impl/norm.rs:99–100`; `faer_impl/norm.rs:111–112`; CUDA `:116–117`).
  - `-2`: smallest singular value (`min`) (`blas_impl/norm.rs:101–102`; `faer_impl/norm.rs:113–114`; CUDA `:118–119`).
  - `1`: max column sum of `|a|` (`sum` over rows, then `max` over columns) (`blas_impl/norm.rs:94–95`; `faer_impl/norm.rs:106–107`; CUDA `:111–112`).
  - `-1`: min column sum (`blas_impl/norm.rs:96–97`; `faer_impl/norm.rs:108–109`; CUDA `:113–114`).
  - `inf`: max row sum (`sum` over columns, then `max` over rows) (`blas_impl/norm.rs:82–85`; `faer_impl/norm.rs:94–97`; CUDA `:100–102`).
  - `-inf`: min row sum (`blas_impl/norm.rs:86–89`; `faer_impl/norm.rs:98–101`; CUDA `:103–105`).
- These match NumPy's matrix norm table (`numpy/linalg/_linalg.py:2821–2846`; norm doc table `:2648–2661`) and Array API's matrix_norm table (stub `:421–447`), for RowMajor inputs and the standard cases.
- `resolve_matrix` accepts only the eight mathematical orders plus `None`; `P(0)`, `P(3)`, `P(0.5)` etc. are rejected (`traits_def.rs:1102–1109`), whereas vector norms accept them.
- Empty matrix: returns 0 (zeros of the appropriate output shape) for all orders, including min-based and SVD-based orders (`blas_impl/norm.rs:63–69`; `faer_impl/norm.rs:76–81`; CUDA `:80–87`); this deliberately diverges from NumPy (see §3.8 and module docs `faer_impl/norm.rs:13–21`; `blas_impl/norm.rs:11–19`).
- Complex `|a|`: elementwise modulus; Fro via conjugate product; 1/±inf sums use modulus; SVD singular values real nonnegative; output `T::Real`.
- Abs for 1/±1/±inf is `abs_f(&a)` (complex modulus for complex; `blas_impl/norm.rs:83–97`).
- SVD backends: CPU `?GESDD` without U/V (`rstsr-blas-traits/src/lapack_svd/gesdd.rs:115`; helper `rstsr-linalg-traits/src/blas_impl/svdvals.rs:1–40`; module doc `blas_impl/norm.rs:1–19` says GESDD without U/Vᵀ); CUDA/HIP `?GESVD` without U/V (`crates-device/rstsr-cuda/src/linalg/func_impl/svdvals.rs:1–48`; `ref_impl_blas.rs:818–846`, default driver `"gesvd"` at `:834`); faer `faer_impl_svdvals_f` (faer SVD; `faer_impl/norm.rs:7–8,93`; `faer_impl/svdvals.rs`).
- GESDD vs GESVD vs faer SVD can differ in the last bits of singular values, especially for ill-conditioned/degenerate matrices; the shared + faer golden tests use fixed values on the same generated data (see §3.9) and pass within `1e-8`/`1e-6` on the tested machines (per test tolerances; not re-run here). CPU SVD order and CUDA SVD order use different LAPACK routines (GESDD vs GESVD), so last-bit differences are expected; docs should not promise exact bit parity across devices.
- Reduction L2 is naive `(x*x.conj()).re()` sum then sqrt on CPU (`rstsr-core/src/device_cpu_serial/reduction.rs:312–347`), so huge/tiny values can overflow/underflow without scaling; CUDA reductions likewise naive (device `reduce_unary`/`reduce_ops` kernels); faer norms use the core reduction `l2_norm_with_args_f` (also naive). No `hypot`/scaled norm.
- `1`/`-1`/`±inf` sums also naive; no compensated summation; reduction order may vary with threading/parallelism, affecting low-order bits of large sums (fingerprint tolerance `1e-6` for 1024×1024, comment `.../func_f64/norm.rs:33`).
- No finite check: NaN/Inf propagate; for min/max orders NaN behavior depends on device reduction NaN semantics (not tested/documented; uncertain).
- No tolerance/rank decision; nuclear norm sums all singular values including numerically zero ones.

### 3.8 Reference counterparts and provable differences

- NumPy `np.linalg.matrix_norm(x, /, *, keepdims=False, ord="fro")` (`numpy/linalg/_linalg.py:3439`): implemented as `norm(x, axis=(-2, -1), keepdims=keepdims, ord=ord)` (`:3493`), i.e. always the last two axes; `ord` accepts `None`/`'f'`/`'fro'`/`'nuc'`/`±1`/`±2`/`±inf` (`:2757–2758`, `:2821–2846`); empty matrix raises for `-1`/`-2`/`-inf` depending on shape (see §3.9 and module doc).
- NumPy differences: (1) RSTSR matrix axes follow device order, first two under ColMajor (`blas_impl/norm.rs:72–75`), while NumPy always uses last two; (2) RSTSR `"f"` is invalid, NumPy accepts `'f'` as Fro (`_linalg.py:2841`, `:2758`); (3) RSTSR returns 0 for every empty matrix order, NumPy raises/returns shape-dependently; (4) RSTSR has no `ord=0` matrix norm, NumPy raises for matrix 0 too; (5) RSTSR has no axis argument (fixed matrix axes); (6) RSTSR is single-dtype (`f32/f64/c32/c64`), NumPy casts int inputs; (7) RSTSR keepdims placement follows device order, NumPy always last-two.
- Array API `matrix_norm(x, /, *, keepdims=False, ord="fro")` (`src/array_api_stubs/_2025_12/linalg.py:403–409`): last two axes; ord set `'fro'`, `'nuc'`, `1`, `2`, `inf`, `-1`, `-2`, `-inf` (`:425–447`); real result for complex (`:459–461`); keepdims reinserts last two axes (`:418`); no `'f'`, no `None` (beyond default).
- Array API differences: device-order matrix axes under ColMajor; RSTSR accepts `None`/`NormOrd` extras; RSTSR supports only f32/f64/c32/c64; empty-input divergence (Array API leaves empty specifics to implementations/does not state RSTSR's 0 rule); RSTSR has no type promotion; RSTSR `keepdims` placement follows device order.
- SciPy `scipy.linalg.norm` (`scipy/linalg/_misc.py:23`): no separate `matrix_norm`; `axis=None` with 2-D input computes matrix norm default Fro; matrix/vector determined by `axis` length (int or 2-tuple); `check_finite=True`; RSTSR split functions, no `axis`, no `check_finite`, no 2-tuple axis selection.
- LAPACK: `nuc`/`±2` are implemented through SVD routines (`?GESDD` CPU, `?GESVD` CUDA/HIP), not a dedicated `?LAN` norm routine; `1`/`±1`/`±inf`/Fro are RSTSR reductions (not BLAS `?LAN*` calls); no LAPACK `?LANSY` etc. here.
- Array API spec typo note: the prose after the ord table swaps the 1/2/inf descriptions (`_2025_12/linalg.py:448–452`: `ord=1` described as p=1 max column sum (correct), `ord=2` described as p=inf max row sum and `ord=inf` as p=2 largest singular value — both wrong); the table itself (`:421–447`) is correct. Do not copy the swapped prose.
- Existing crate docs claim `matrix_norm` matches Array API (`rstsr/src/docs/array_api_standard_extension.md:13`): true for RowMajor and the listed orders, but the ColMajor axis convention, `None`/extra ord forms, and dtype restrictions are RSTSR deviations that should be noted in the new docstrings.

### 3.9 Existing tests

- Shared BLAS/CUDA/HIP body `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/norm.rs`:
  - `test_matrix_norm` (`:4–33`): NumPy 2×2 case `[[1,3],[5,7]]`; default/Fro `sqrt(84)`; nuc 10; 1 = 10; -1 = 6; 2 = 9.123105625617661; -2 = 0.8768943743823404; inf = 12; -inf = 4; keepdims `("fro", true)` → `[1,1]`; errors for 0, 3, `"nofro"`.
  - `test_matrix_norm_fingerprint` (`:34–60`): 1024×1024 fro `1024.3940160067925`, 1 `896.2903422153938`, -1 `749.990955316318`, inf `880.5882890483025`, -inf `751.5018181471687`; 256×256 nuc `3489.4333709872717`, 2 `31.60505689274653`, -2 `0.041947979102626105`; tolerances `1e-6`/`1e-8`; comment notes reduction order differs from NumPy.
  - `test_matrix_norm_nd` (`:62–81`): RowMajor stacked `[2,2,2]`; nuc `[10,20]`; fro slot values; `("nuc", true)` shape `[2,1,1]`.
  - `test_matrix_norm_nd_colmajor` (`:82–104`): ColMajor 2×2 and `[2,2,2]` stack with first-two axes; nuc 10/20.
  - `test_matrix_norm_layouts` (`:106–209`): both orders, in-order and off-order stack storage, strided stack views; every order compared against per-slot 2-D results (tolerance `1e-12 + 1e-12*|ref|`); SVD orders gather off-order slots.
  - `test_norm_empty` (`:305–334`): `[0,2]` matrix all orders → 0; `[0]` vector all orders → 0; empty batch `[0,1,1]` -inf → shape `[0]`; `[0,3]` vector axis 1 → shape `[0]`.
  - `test_norm_overloads` (`:335–372`): matrix forms (`&a`, `"fro"`, `1`, `2.0`, `inf`, `("fro", true)`, `true`, default args); vector forms; 1-D matrix_norm err; 0-D vector_norm = |x| shape `[]`.
- Shared complex body `.../func_c64/norm.rs`: `test_matrix_norm` (`:4`); `test_matrix_norm_fingerprint` (`:26`); `test_matrix_norm_layouts` (`:56`); `test_vector_norm` (`:141`); `test_vector_norm_fingerprint` (`:156`); `test_norm_empty` (`:175`).
- Faer tests `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs`:
  - `test_matrix_norm` (`:713–737`): same NumPy 2×2 values; `("fro", true)` shape `[1,1]`; errors for 0, 3, `"nofro"` via `matrix_norm_f`.
  - `test_matrix_norm_nd` (`:740–758`): stacked `[2,2,2]` nuc `[10,20]`, fro, `("nuc", true)` → `[2,1,1]`.
  - `test_matrix_norm_nd_colmajor` (`:760–778`): ColMajor; 2×2 values and stack nuc 10/20.
  - `func_c64.rs` `test_matrix_norm` (`:350–362`): complex 2×2; fro `sqrt(32)`; 1-norm `2 + sqrt(17)`; inf `3 + sqrt(17)`; real output via `.to_scalar()` into f64.
- CUDA/HIP dedicated:
  - `vector_norm_entry_serves_the_orders_and_axes` (`test_linalg_entries.rs:284`): forms `&x`, `x.view()`, `x.clone()`, `(x.view(), None)`; orders 1/0/inf/-inf/3; axes/keepdims row/col checks; `"fro"`/`"nuc"` → `InvalidValue`; bad axis on empty → `AxisError`; empty batch shape `[0]`.
  - `empty_systems_take_the_early_returns` (`:1417`): norm of empty zeros → 0.0 (in addition to solve cases).
  - No dedicated CUDA/HIP matrix_norm entry test name was found beyond the shared body (`crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs` lists `norm`; shared body covers matrix_norm); CUDA/HIP f32/c32 matrix_norm are not tested.
- `rstsr/tests/cheatsheet_linalg.rs:169` `matrix_power_rank_norm`: `matrix_norm(&a)` fro `sqrt(30)` (faer, requires `linalg`).
- No test covers `ColMajor` `matrix_norm` with an empty batch, or `(0,0)`/`(2,0)` shapes on faer (faer's `test_norm_empty` only uses `[0,2]`).

### 3.10 Uncertainties and derived-only points

- Runtime exact behavior for `matrix_norm` SVD non-convergence is untested; CPU GESDD info<0 mapping for NaN produces a misleading "illegal argument ... internal bug" message (derived from LAPACK docs + `map_lapack_info`).
- CUDA/HIP SVD failure under default flags: NaN-filling `s` then reducing via max/min/sum; whether the final norm is NaN or some max/min ignores it is not tested and depends on reduction NaN semantics (uncertain).
- Faer SVD error mapping for matrix_norm is `FaerError("Faer SVD singular values error: {e:?}")` at `faer_impl/svdvals.rs:14–17`; not tested (no SVD-failure fixture for norms).
- `NormOrd::P(NaN)` for matrix_norm is rejected at resolve; for vector_norm it produces NaN (derived, untested).
- `matrix_norm` on huge/tiny values can overflow/underflow in Fro/1/±inf reductions and in SVD; no scaling documented; untested.
- Underlying `GESDD` vs `GESVD`/faer SVD differences for degenerate matrices: no test with repeated singular values; fingerprint tests are on random data and pass on the tested backends (not re-run here).
- CUDA/HIP `matrix_norm` on strided inputs: code materializes a contiguous copy first (`norm.rs:69–75`); correctness is covered indirectly by shared `test_matrix_norm_layouts` (CUDA test body), but no dedicated allocation assertion.
- `keepdims` with a 2-D input and `ColMajor`: output `[1,1]`; tested for ColMajor stacks at `[2,1,1]`? Shared `test_matrix_norm_nd_colmajor` only tests `nuc` without keepdims; faer `test_matrix_norm_nd` tests keepdims only RowMajor. So ColMajor keepdims is derived from `matrix_out_shape`.
- The source module docs (`faer_impl/norm.rs:13–21`, `blas_impl/norm.rs:11–19`) are accurate about NumPy's empty-input shape dependence, but faer's `test_norm_empty` comment (`rstsr-linalg-traits/tests/test_faer_func/func_f64.rs:1011–1012,1018–1021`) says "NumPy: every order ... is 0", which is wrong; do not copy that test comment into docs.

## 4. `vector_norm`

### 4.1 Call forms per device and impl blocks

`vector_norm` takes a single tensor or `(tensor, args)` where `args: TryInto<VectorNormArgs>`; `VectorNormArgs` includes `ord`, `axes`, `keepdims`.

| Device | Single-tensor impl rows | `(Tr, A)` impl | Output |
| --- | --- | --- | --- |
| `DeviceFaer` | `faer_impl/norm.rs:261–278` (impl `:261`): `&TensorAny<R,T,DeviceFaer,D>`, `TensorView`, `Tensor`; `R: DataAPI<Data=Vec<T>>` | `faer_impl/norm.rs:286–307` (impl `:286`) | real `TR = T::Real` (`:261–269,286–294`) |
| CPU BLAS | `blas_impl/norm.rs:234–250` (impl `:234`) | `blas_impl/norm.rs:252–274` (impl `:252`) | `Tensor<T::Real, DeviceBLAS, IxD>` |
| CUDA/HIP | `crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:267–283` (impl `:267`): same three kinds, `R: DataAPI<Data=CudaBuffer<T>>` | CUDA `norm.rs:285–305` (impl `:285`) | `Tensor<T::Real, DeviceCuda, IxD>` |

- Single-argument call `vector_norm(&x)`/`vector_norm(x.view())`/`vector_norm(x)` uses `VectorNormArgs::default()` = `{ ord: None → 2, axes: None → all axes, keepdims: false }` (`traits_def.rs:1191–1194`; kernels `blas_impl/norm.rs:234–250`; `faer_impl/norm.rs:261–278`; CUDA `:267–283`).
- `(x, args)` accepts exactly the `VectorNormArgs` forms in §0.3: `NormOrd`, `&str`, `isize`, `f64`, `()`, `Option<()>`, `bool`, `(ord, bool)`, `(ord, AxesIndex<isize>)`, `(ord, AxesIndex<isize>, bool)` for `ord ∈ {NormOrd, &str, isize, f64}`; plus `VectorNormArgs` itself and `FromStr("fro"/"nuc")`.
- Axes must be an `AxesIndex<isize>`: `AxesIndex::None`, `AxesIndex::Val(isize)`, `AxesIndex::Vec(Vec<isize>)`; conversions `From<i64/isize/...>`, `From<Vec<isize>>`, `From<[isize; N]>`, tuple `TryFrom<(F1..F10)>` (`rstsr-common/src/axis_index.rs:23–381`).
- Forms tested in shared `test_norm_overloads`: `&v`, `(v.view(), 1)`, `(v.view(), (2, AxesIndex::Val(0)))`, `(vv.view(), (2, AxesIndex::Val(1)))`, `(vv.view(), (2, AxesIndex::Val(1), true))`, `(vv.view(), (NormOrd::None, AxesIndex::None, true))`, errors for `(2, AxesIndex::Val(5))` and `"fro"` (`rstsr-blas-traits/.../func_f64/norm.rs:352–372`); faer `test_vector_norm` (`func_f64.rs:969–988`) and `test_vector_norm_axis` (`:990–1008`).
- Non-forms: no `(axes)` alone; no `(axes, ord)`; no `(ord, bool, axes)`; no bare integer/tuple axis (must be wrapped in `AxesIndex`); no f32 order (use f64 or isize); no `String`; no separate `axis=` keyword (Rust positional tuple only).
- `AxesIndex::from(())` is `Vec([])`, not `None` (`axis_index.rs:81–86`); passing it reduces no axes (derived; see §4.10).
- 0-D tensor input is valid: `vector_norm(&x0)` on a scalar returns `|x|` with 0-D output (shared `test_norm_overloads` `.../func_f64/norm.rs:369–372`); `AxesIndex::None` on a 0-D input means all zero axes, still a whole reduction.
- `(x, ())`/`(x, None)` mean default args (derived from `TryFrom<()>`/`Option<()>`; not tested for vector).

### 4.2 Ownership and scratch

- All impls take a read-only view; the input is never modified (`blas_impl/norm.rs:242–245,260–264`; `faer_impl/norm.rs:269–272,302–305`; CUDA `:275–279,293–297`).
- Output always freshly allocated; empty input yields zeros (`blas_impl/norm.rs:145–159`; `faer_impl/norm.rs:158–172`; CUDA `:218–226`).
- Non-Fro orders copy to `abs_f(&a)` (or `sign_f(abs_f(&a))` for `p=0`) before reduction (`blas_impl/norm.rs:162–174`; `faer_impl/norm.rs:175–187`; CUDA `:235–247`); `p=2`/default uses `l2_norm_with_args_f(&a, ...)` directly without an abs copy (comment says so for matrix; same pattern in vector branches).
- General-p path allocates the `pow_f(&abs_a, exp)` tensor, then the reduction, then a final `pow_f(&s, inv_exp)` (`faer_impl/norm.rs:190–195`; `blas_impl/norm.rs:177–182`; CUDA `:250–255`).
- CUDA/HIP materializes a contiguous copy when the input is strided in both orders (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:190–196`; same for matrix at `:69–75`), then keeps the owned buffer for the reduction.
- Faer vector reductions run inside `with_parallel(&device, ...)` at `faer_impl/norm.rs:174` (matrix reductions at `:89`; helper `faer_impl/batch.rs:14–25`).
- No SVD and no LAPACK workspace for `vector_norm`; only reduction allocations (CPU reduction kernels in `rstsr-core`; CUDA device reductions).
- No assertion on norm allocation counts in tests.

### 4.3 Shapes, batch, axes, outputs, keepdims

- Any input rank is accepted, including 0-D (`blas_impl/norm.rs:124–186`; `faer_impl/norm.rs:130–199`; CUDA `:187–263`); no rank check (unlike `matrix_norm`).
- Axes are positions in the input's shape, independent of device memory order; this is the key difference from `matrix_norm` (`faer_impl/norm.rs:147–158`; `blas_impl/norm.rs:134–145`; CUDA `:197–218`).
- `AxesIndex::None` (default): reduces all axes → 0-D output (or all-ones shape with `keepdims=true`) (`faer_impl/norm.rs:150–169`; shared test `test_vector_norm_axis` `.../func_f64/norm.rs:250–273`; 0-D input test `:369–372`).
- `AxesIndex::Val(k)` or `Vec([...])`: negative axes normalized; duplicates rejected; out-of-range → `AxisError` (`rstsr-common/src/axis_index.rs:390–423`); output shape keeps remaining axes in ascending original order; `keepdims=true` inserts 1 at each reduced axis (`fer_impl/norm.rs:158–173`; `rstsr-core/src/tensor/reduction.rs:557–575`; examples: 3×3 axis 0 → shape `[3]`; axis 1 keepdims → `[3,1]`; `(None, keepdims)` → `[1,1]`; shared tests `.../func_f64/norm.rs:253–270`).
- `AxesIndex::None` on an empty tensor: output shape `[]` (0-D) or `[1,...,1]` (ndim singletons) with `keepdims` (derived from `axes_norm = 0..ndim` empty branch at `faer_impl/norm.rs:150–169` / `blas_impl/norm.rs:137–159`; not directly tested with keepdims).
- Empty input (`shape().contains(&0)`): returns zeros of the computed output shape for every order, after order resolution and axes validation (`blas_impl/norm.rs:145–159`; `faer_impl/norm.rs:158–172`; CUDA `:218–226`); tested shared `test_norm_empty` for `[0]` vector, `[0,3]` with axis 1, and `[0]`-batch cases; CUDA entry test adds bad-axis-on-empty → `AxisError`.
- For an empty input with a non-reduced axis, that axis keeps its 0 length in the output (e.g. `[0,3]` axis 1 → `[0]`); with keepdims, reduced axes become 1 (`[0,1]`?) — derived from the shape loop `is_reduced`/`keepdims.then_some(1)` (`blas_impl/norm.rs:150–157`); only non-keepdims empty-batch shape is tested.
- For 0-D input (`shape == []`), `axes_norm = []`; no axes reduced; `AxesIndex::None` whole reduction gives the same `|x|` or `sign` behavior (derived from `reduction.rs:603–611`; test asserts `vector_norm(0-D) == |x|`).
- Keepdims and axes: `keepdims` reinserts singleton dims at the reduced axes, preserving the original rank and axis order; `AxesIndex::None` + keepdims yields `[1; ndim]` (tested for 2-D `[1,1]` at `.../func_f64/norm.rs:265`; faer `:997–1001`).
- No broadcasting across tensors (single input); batch is whatever axes are not reduced.

### 4.4 Order-dependent defaults and conventions

- `vector_norm` is **not** order-dependent: axes are explicit shape positions and default `AxesIndex::None` reduces all axes; changing `device.set_default_order` does not change which axes are reduced (`rstsr-blas-traits/.../func_f64/norm.rs:274–304` tests both orders and gets the same norms).
- Default order is `P(2)` (`traits_def.rs:1115`); default axes `None` (all) and `keepdims = false` (`traits_def.rs:1191–1194`).
- `vector_norm` is the only one of the four families that accepts a default that reduces all axes (matrix_norm always reduces a fixed pair).
- The axes convention matches NumPy `vector_norm(x, axis=...)` and Array API `vector_norm` (axes positions; `None` flatten) — no ColMajor caveat, except that matrix axes of stacked inputs are irrelevant here.

### 4.5 Panics and errors (exact variants/lines)

| Trigger | Variant | Payload message | Citation |
| --- | --- | --- | --- |
| unknown order string | `InvalidValue` | `"invalid norm order '{s}'"` (conversion) | `traits_def.rs:1143` |
| `"fro"` / `"nuc"` order | `InvalidValue` | `"vector_norm: 'fro' is not a vector norm order"` / `"vector_norm: 'nuc' is not a vector norm order"` | `traits_def.rs:1117–1118` |
| general-p order out of range | `InvalidValue` | `"vector_norm: order {p} out of range"` (only if `TR::from_f64` fails) | `faer_impl/norm.rs:189`; `blas_impl/norm.rs:176`; CUDA `:249` |
| bad axis (`Val`/`Vec` element out of range) | `AxisError` | structured `AxisError { axis: original, ndim }` (no free-text payload) | `rstsr-common/src/axis_index.rs:397–409`; variant `rstsr-common/src/error.rs:26–31`; tested `.../func_f64/norm.rs:269,371`; CUDA entry `test_linalg_entries.rs:284` area |
| duplicate axes | `InvalidValue` | `"Duplicate axes are not allowed."` | `rstsr-common/src/axis_index.rs:413–421` |
| invalid `AxesIndex::None` reaching `normalize_axes_index` | `InvalidValue` | `"Axes argument cannot be None for this operation."`; not reachable from the public vector_norm entry (None handled separately) | `axis_index.rs:394–396`; handled at `faer_impl/norm.rs:150–152` |
| empty input with bad order/axis | `InvalidValue`/`AxisError` | order resolved/validated before empty short-circuit, so it errors rather than returning zeros | order `faer_impl/norm.rs:147`; axes `:155`; empty `:160`; same order in BLAS/CUDA |
| suffix-less anchor on any error | panic | `RSTSR Error: <Debug of variant>` | `rstsr-common/src/error.rs:107–123` |

- Fallback unreachable messages: `InvalidValue("vector_norm: invalid norm order")` (`faer_impl/norm.rs:197–198`; `blas_impl/norm.rs:184–185`; CUDA `:258–259`), after `resolve_vector` has already accepted only valid variants.
- There is no general `UnImplemented` path for vector_norm; no SVD; no device-mismatch check (single tensor).
- CUDA/HIP: no info slot for these reductions; errors are shape/axes/order only; `AxisError` is asserted in `vector_norm_entry_serves_the_orders_and_axes` for a bad axis on an empty input (`crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs:284`).
- `NormOrd::P(NaN)` is accepted by `resolve_vector` (`traits_def.rs:1116`) and produces NaN through the general-p path (derived; not tested).

### 4.6 Device support and facade features

- Supported on Faer, six CPU BLAS devices (`linalg`), CUDA, HIP; not `DeviceCpuSerial`/`DeviceCpuNaive` (§0.2).
- Feature requirements as in §0.2/§1.6.
- CUDA/HIP vector_norm bounds: `T: CudaBlasFloat`, `T::Real: CudaBlasFloat + ReduceAcc + num::Float`, no solver-driver bound (`crates-device/rstsr-cuda/src/linalg/func_impl/norm.rs:267–283,285–305`); unlike matrix_norm, no `CusolverGesvdDriverAPI` bound (derived from the impl block, which does not list it).
- CPU BLAS vector_norm uses only reductions (no LAPACK call), yet its impl blocks still require `DeviceBLAS: LapackDriverAPI<T>` (`blas_impl/norm.rs:234–241,252–260`), the same bound used by matrix_norm (which needs LAPACK for SVD); in practice this does not restrict dtypes beyond `f32/f64/c32/c64`.
- Dtype support: same four scalar types; output `T::Real` (real).
- CUDA/HIP f32/c32 vector_norm: shared CUDA test family covers f64/c64 only; `entries_serve_f32_and_c32` does not include norms (`test_linalg_entries.rs:161`), so f32/c32 norm entries are untested on CUDA/HIP (the code is generic over `CudaBlasFloat` and `T::Real`).
- No `vector_norm` tests on CPU BLAS for a backend other than the test target; shared body runs on all CPU BLAS crates when their test suites are enabled.

### 4.7 Numerical conventions

- Orders:
  - default/2: `sqrt(sum |x|^2)`; uses `l2_norm_with_args_f` (`blas_impl/norm.rs:168–170`; `faer_impl/norm.rs:180–182`; CUDA `:240–242`).
  - 1: `sum |x|` (`blas_impl/norm.rs:171`; `faer_impl/norm.rs:181–183`; CUDA `:243`).
  - 0: count of nonzero entries (`sum sign(|x|)`; `sign` real −1/0/1 with `sign(0)=0`; complex maps to modulus first, so a complex zero vector entry is 0 and any other entry is 1) (`faer_impl/norm.rs:184–186`; `blas_impl/norm.rs:173`; CUDA `:245`; `rstsr-core/src/device_cpu_serial/operators/op_binary_common.rs:346–355`).
  - +inf: `max |x|`; -inf: `min |x|` (`faer_impl/norm.rs:175–176`; `blas_impl/norm.rs:162–163`; CUDA `:235–236`).
  - general p (not 0,1,2,±inf): `(sum |x|^p)^(1/p)` via float `pow_f` (`faer_impl/norm.rs:188–196`; `blas_impl/norm.rs:175–183`; CUDA `:248–256`).
  - `p < 0` is accepted and uses the general formula; e.g. `p=-1` on `[1,2,3,4]` is `12/25`, `p=-2` is `(205/144)^-0.5` (shared test `.../func_f64/norm.rs:217–218`); `p=3` gives `100^(1/3)` (`:219`).
  - NumPy/Array API define negative vector orders as `(sum |x|^p)^(1/p)` too (`numpy/linalg/_linalg.py:2809–2814`; Array API table `:936–942`); for `p=-1` NumPy uses general path (`absx **= -1; sum; ** -1`), matching RSTSR; RSTSR does not special-case `-1`/`-2` in vector_norm.
- `±inf` via enum vs `P(±inf)`:
  - `f64::INFINITY`/`NEG_INFINITY` and `NormOrd::Inf`/`NegInf` use max/min branches.
  - `NormOrd::P(f64::INFINITY)`/`P(NEG_INFINITY)` resolve as numeric p in vector_norm (`resolve_vector` passes `P(_)_` at `traits_def.rs:1116`) and take the general path; derived outcome is unusual (e.g. `(sum |x|^inf)^0`; `pow(x, inf)` → 0/∞/1 and `y^0 → 1` for positive finite/infinite y, so typically 1; NaN if any input NaN). Not tested; do not document `P(±inf)` as equivalent to ±inf for vectors.
- Empty input: 0 for all orders (see §4.3), diverging from NumPy:
  - NumPy vector empty: `ord=1/2/inf` → 0 (test `test_vector_norm_empty`, `numpy/linalg/tests/test_linalg.py:2468–2474`; `+inf` uses `initial=0` at `_linalg.py:2788`); `ord=-inf` → raises (min without identity, `_linalg.py:2789–2790`); negative orders `-1`/`-2` → `0 ** negative = inf` (`_linalg.py:2809–2814`).
  - RSTSR returns 0 for `-1`, `-2`, `-inf` too (shared `test_norm_empty` `.../func_f64/norm.rs:321–325`; module doc `faer_impl/norm.rs:17–19`).
- Numerical precision: L2 naive sum of squares (`rstsr-core/src/device_cpu_serial/reduction.rs:312–347`); no scaling/hypot; overflow/underflow risk for extreme magnitudes; general-p uses `powf`, also unscaled; sums use ordinary summation (parallel reduction order may vary); fingerprinted tests use tolerance `1e-6` for large cases (`.../func_f64/norm.rs:232–249`).
- `p=0` on NaN: `abs=NaN`, `sign(NaN)=NaN`, so result NaN (derived from sign behavior comment; untested).
- `inf`/`-inf` on NaN: device max/min NaN semantics (not tested; uncertain).
- No finite checks; no `check_finite` counterpart; no dtype promotion.

### 4.8 Reference counterparts and provable differences

- NumPy `vector_norm(x, /, *, axis=None, keepdims=False, ord=2)` (`numpy/linalg/_linalg.py:3502`): `axis` int, any tuple, or None; None ravels and reduces all (`:3564–3568`); tuple axes any number (`:3570–3580`); `ord` numeric only; string ord raises ValueError (`:2807–2808`); negative orders general p (`:2809–2814`); `0` counts nonzeros (`:2791–2797`); `+inf` max with `initial=0` (`:2787–2788`); `-inf` min (`:2789–2790`); empty behavior as above.
- NumPy differences: (1) `p=0` — NumPy `(x != 0).sum()`; RSTSR `sum sign(|x|)`; for finite real/complex inputs the results agree, for NaN: NumPy `NaN != 0` is True → counts NaN as nonzero (1), whereas RSTSR `sign(|NaN|)` = NaN → sum NaN (derived; check NumPy line `:2792–2797`); (2) empty input: RSTSR 0 for all orders; (3) RSTSR accepts `NormOrd`/string/`isize`/`f64` ord spellings, rejects `"inf"` string; NumPy numeric only; (4) RSTSR axes must be `AxesIndex` and paired with an ord; NumPy has independent `axis`; (5) RSTSR supports only f32/f64/c32/c64 (NumPy casts ints to float at `_linalg.py:2750–2752`); (6) RSTSR 0-D input works (NumPy vector_norm has `# Note: np.linalg.norm() doesn't handle 0-D arrays` at `:3564–3565` and ravels, so maybe also works; not a difference to assert without testing); (7) RSTSR `p=-1`/`-2` use general formula, same as NumPy's vector path; (8) RSTSR's `AxesIndex::Vec` order is normalized/sorted and output axes ascending; NumPy transpose+reshape then restores axis order ascending (same result).
- SciPy `scipy.linalg.norm` (`scipy/linalg/_misc.py:23`): unified norm; with `axis` int computes vector norm; default `ord=None` on 1-D = 2-norm; `axis=None` + `ord=None` on any array = `norm(a.ravel())` 2-norm (`_misc.py:33–38`, implementation at `:159` fast path); `check_finite=True`; matrix ord table includes `0` as `--` for matrices. RSTSR differences: separate `matrix_norm`/`vector_norm`; no `axis` selection; no `check_finite`; no `axis=None` + `ord` dispatch (vector_norm always vector; matrix_norm always matrix pair); empty/NaN behavior differences; only four scalar types.
- Array API `vector_norm(x, /, *, axis=None, keepdims=False, ord=2)` (`_2025_12/linalg.py:895–903`): axis int/tuple/None (`:907`), negative axes, default None = all; `ord` real numeric including 0, ±1, ±2, ±inf, general p both ≥1 and <1 (table `:911–945`); real result for complex (`:949–950`); keepdims reinserts reduced axes (`:909`). RSTSR matches the semantic table for RowMajor-agnostic axes and accepts extra ord spellings; differences: RSTSR `p=0` NaN behavior (derived), empty behavior, dtype restriction/no promotion, no standard type promotion, and `AxesIndex` vs raw `axis`; RSTSR cannot express `axis` without also supplying `ord` (ord defaults only when the whole args is omitted/default).
- Netlib LAPACK/BLAS: no LAPACK norm routine used; `vector_norm` is pure reduction (no `?NRM2` call in these code paths — the reduction framework is used, `blas_impl/norm.rs:124–186`); note SciPy's `norm` has a BLAS `nrm2` fast path (`scipy/linalg/_misc.py:159`), RSTSR's vector L2 does not call `nrm2`.

### 4.9 Existing tests

- Shared body `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/norm.rs`:
  - `test_vector_norm` (`:210–231`): `[1,2,3,4]`; default/2 = `sqrt(30)`; 1 = 10; 0 = 4; -1 = 12/25; -2 = `(205/144)^-0.5`; 3 = `100^(1/3)`; inf = 4; -inf = 1; `"fro"`/`"nuc"` errors.
  - `test_vector_norm_fingerprint` (`:232–249`): 1024 golden values (see file; tolerance `1e-6`).
  - `test_vector_norm_axis` (`:250–273`): 3×3 `x`; axis 0 l2 → `[sqrt(45), sqrt(66), sqrt(93)]`; `None` flatten → `sqrt(204)`; `(NormOrd::None, AxesIndex::None, true)` → shape `[1,1]`; bad axis `(2, AxesIndex::Val(5))` err.
  - `test_vector_norm_layouts` (`:274–304`): both orders; strided slice; off-order stack; both equal dense/in-order norms.
  - `test_norm_empty` (`:305–334`): empty vector all orders 0; empty axis cases; empty batch.
  - `test_norm_overloads` (`:335–372`): overloads and 0-D case; bad axis/string errors.
- Shared complex body `.../func_c64/norm.rs`: `test_vector_norm` (`:141`), `test_vector_norm_fingerprint` (`:156`), `test_norm_empty` (`:175`).
- Faer tests:
  - `test_vector_norm` (`func_f64.rs:969–988`): `[1,2,3,4]`; default/2 `sqrt(30)`, 1 = 10, 0 = 4, -1 = 12/25, -2 = `(205/144)^-0.5`, 3 = `100^(1/3)`, inf = 4, -inf = 1; `"fro"`/`"nuc"` err.
  - `test_vector_norm_axis` (`:990–1008`): 3×3 axis 0, default flatten, keepdims `[1,1]`, bad axis err.
  - `test_norm_empty` (`:1010–1038`): empty matrix/vector all orders 0; empty batch shapes.
  - `func_c64.rs` `test_vector_norm` (`:364–374`): `c64` values `[3+4j, 0]`: default 5, inf 5, 0-norm 1.
- CUDA/HIP dedicated: `vector_norm_entry_serves_the_orders_and_axes` (`test_linalg_entries.rs:284`): forms `&x`, `x.view()`, `x.clone()`, `(x.view(), None)`; orders 1/0/inf/-inf/3; axes/keepdims row/col; `"fro"`/`"nuc"` `InvalidValue`; bad axis on empty `AxisError`; empty batch `[0]`; `empty_systems_take_the_early_returns` (`:1417`) includes empty norm 0.0.
- `rstsr/tests/cheatsheet_linalg.rs:169` `matrix_power_rank_norm`: `vector_norm(&v)` = 5; `vector_norm((&v, f64::INFINITY))` = 4 on `[1,2,3,4]` (faer).
- No dedicated CPU-BLAS single-backend test file for norms beyond the shared body; no f32/c32 norm tests on any device (faer/CPU/shared all f64/c64) and no CUDA/HIP f32/c32 norm entry tests.

### 4.10 Uncertainties and derived-only points

- `AxesIndex::from(())` = `Vec([])` reduces no axes; exact result under the reduction framework (likely elementwise `|x|`/`sign`) is derived from `dim_split_axes` + reduce layout, untested; docs must not equate `()` with `None` or "all axes".
- `NormOrd::P(NaN)` and `NormOrd::P(±inf)` for vector_norm: derived outcomes (NaN; ~1), untested; do not present `P(±inf)` as equivalent to `Inf`/`NegInf`.
- `p=0` on NaN: derived difference from NumPy (`NaN != 0` counts as nonzero in NumPy); untested.
- Empty input with `keepdims=true` and reduced axes, or with non-reduced zero axes, is derived from the shape loop; only non-keepdims empty-batch and empty-vector cases tested.
- 0-D input with axes `Val(0)` would be an `AxisError` (ndim=0); not tested.
- `AxesIndex::Vec` with unsorted axes (e.g. `[1,0]`) is sorted by `normalize_axes_index(..., sort=true)` for validation; reduction uses the original axes order for the split, but output shape uses ascending remaining axes; result should be order-independent; not tested with unsorted input.
- General-p numerical accuracy/overflow for extreme p or values; `TR::from_f64` failure condition for f32 with huge p is unclear (num-traits behavior); `out_of_range` message likely unreachable for f32/f64 (uncertain).
- CUDA/HIP reduction NaN semantics for max/min and the resulting `±inf` orders on NaN data: untested.
- Faer vs CPU vs CUDA L2 reduction order differences (parallelism) are within tested tolerances for the fixtures but not quantified generally.
- No test covers `vector_norm` with a complex input on CPU/CUDA (shared `func_c64` has complex tests; faer c64 vector test covers 3+4j; CPU/CUDA f64/C64 shared body runs the shared c64 norm tests, so complex is covered there at least for the shared fixture).

## 5. Cross-family comparison tables

### 5.1 RHS/rank rules for solves

| Case | Faer `solve_general`/`solve_triangular` | CPU-BLAS/CUDA/HIP | NumPy 2.x `solve` | Array API `solve` |
| --- | --- | --- | --- | --- |
| `a [M,M]`, `b [M]` | vector → `x [M]` | vector → `x [M]` | vector → `x [M]` | vector → `x [M]` |
| `a [M,M]`, `b [M,K]` | matrix → `x [M,K]` | matrix → `x [M,K]` | matrix → `x [M,K]` | matrix → `x [M,K]` |
| `a [B,M,M]`, `b [B,M]` | matrix `[B,M]` (unbatched); row check requires `B==M`, then `x [B,M,M]`; not the vector form | vector stack → `x [B,M]` | matrix `[B,M]`; row check requires `B==M`, then `x [B,M,M]`; not vector | matrix; row check requires `B==M`; not vector |
| `a [B,M,M]`, `b [M]` | vector, broadcast → `x [B,M]` | rejected (rank `b` = 0 inner dims) | vector, broadcast → `x [B,M]` | broadcast → `x [B,M]` |
| `a [B,M,M]`, `b [1,M,K]` | matrix, broadcast → `x [B,M,K]` | matrix, broadcast → `x [B,M,K]` | matrix, broadcast | matrix, broadcast |
| `a [B,M,M]`, `b [M,K]` | matrix; `b` unbatched broadcast → `x [B,M,K]` | **vector interpretation** (rank = r-1): row check `K==M`, batch `[M]` vs `[B]`; accepted only if `K==M` and batch broadcasts, yielding `x [B,M]` (not `[B,M,K]`), else error | matrix broadcast → `x [B,M,K]` (NumPy 2.x) | matrix broadcast → `x [B,M,K]` |
| `a [B1,B2,M,M]`, `b [B1,B2,M]` | matrix stack `[B1]` of `[B2,M]`; row check requires `B2==M`; not the vector form | vector stack → `x [B1,B2,M]` | matrix stack; row check requires `B2==M`; not vector | matrix stack; not vector |
| `a [0,0]`, `b [0,K]` / `[0]` | empty → `x` empty (0×K or 0-D/0) | early return; empty `x` | empty-like result | (spec silent) |
| `b` rank 0 | error `b must have at least 1 dimension` | same | error | (spec requires shape) |

- Only Faer implements the Array API/NumPy ≥2.0 "1-D is vector, otherwise matrix" rule; BLAS/CUDA implement the NumPy <2.0 relative-rank rule (`stack.rs:152–167`; `faer_impl/batch.rs:369–372`; NumPy `_linalg.py:417–422,455`; Array API `:730`).
- The Faer-vs-BLAS/CUDA disagreements in the batched rows are derived from each device's rank rule (`faer_impl/batch.rs:369–372`; `stack.rs:152–167`); existing tests cover `[B,M]` as vectors only on BLAS/CUDA (`.../func_f64/solve_general.rs:72–80`) and 1-D `b` with batched `a` only on Faer (`test_faer_func/func_f64.rs:407–428`).
- All devices require square `a` and full-rank input; RSTSR has no `lstsq` fallback in these functions (separate `lstsq` family).
- SciPy `solve` uses structure detection and leading batch dims; it returns empty outputs for empty inputs (`_basic.py:240–245`).

### 5.2 Matrix axes and output ordering

| Family | RowMajor | ColMajor | References |
| --- | --- | --- | --- |
| `solve_general` | inner axes last two; output batch ++ inner | inner axes first two; output inner ++ batch | `stack.rs:19–34`; `faer_impl/batch.rs:38–45,190–202` |
| `solve_triangular` | same | same | same |
| `matrix_norm` | matrix pair = last two; keepdims adds trailing `[1,1]` | matrix pair = first two; keepdims adds leading `[1,1]` | `faer_impl/norm.rs:47–53,84–87`; `blas_impl/norm.rs:32–38,72–75`; CUDA `:32–38,89–95` |
| `vector_norm` | axes explicit; order-independent | same | `faer_impl/norm.rs:147–173`; `axis_index.rs:390–423` |

### 5.3 Empty-input behavior

| Family | Empty input behavior | NumPy equivalent |
| --- | --- | --- |
| `matrix_norm` | 0 (zeros of batch shape, or batch+`[1,1]` keepdims) for every order; also for empty batch | `fro`/`nuc`/`1`/`2`/`inf` → 0; `-1` and `-inf` shape-dependent (raise or 0); `-2` raises; `(0,0)` raises for all min-based; tests `test_matrix_norm_empty` `numpy/linalg/tests/test_linalg.py:2440–2449`; code `_linalg.py:2821–2845` |
| `vector_norm` | 0 for every order (after order/axes validation); 0 for empty batch | `1`/`2`/`inf` → 0; `-inf` raises; `-1`/`-2` → inf; test `test_vector_norm_empty` `:2468–2474`; code `_linalg.py:2787–2814` |
| `solve_general`/`solve_triangular` | 0×0/empty-batch/empty-RHS early returns; empty output; no error/poison (CPU driver `lapack_solve/gesv.rs:49–52`; CUDA `lapack_solve/gesv.rs:86–89`; TRSM `blas3/trsm.rs:59–64,127–130`; CUDA test `test_linalg_entries.rs:1417`) | solve: NumPy empty returns empty-like; SciPy returns empty (`_basic.py:240–245`); solve_triangular: SciPy returns empty (`_basic.py:371–378`) |

- RSTSR module docs already state the matrix/vector empty divergence accurately (`faer_impl/norm.rs:13–21`; `blas_impl/norm.rs:11–19`); cite this behavior, but avoid copying the wrong NumPy summary from faer's `test_norm_empty` comment (`func_f64.rs:1011–1012,1018–1021`).

### 5.4 Singularity and validation summary

| Aspect | Faer | CPU BLAS | CUDA/HIP |
| --- | --- | --- | --- |
| `solve_general` singular `a` | silent inf/NaN solution, `Ok` (SVD reciprocals, no rank check) | `Err(InvalidValue("Lapack GESV (info = k)"))` (`lapack_solve/gesv.rs:76–77`; `util_error.rs:15–35`) | default: `Ok`, failed slice NaN-filled + recorded; `linalg_check_info`: `Err(InvalidValue("... Lapack GESV failed at slice i (info = v)"))` (`info.rs:71–107`) |
| `solve_triangular` zero diagonal | silent division by zero; `Ok` | silent; `?TRSM` no info | silent; `cublas trsm`; tested `Ok`+no poison (`test_linalg_entries.rs:268`) |
| `matrix_norm`/`vector_norm` NaN/Inf | propagate; SVD error → `FaerError` | reductions propagate; GESDD NaN → info=-4 → misleading "illegal argument" message (derived); GESDD non-convergence → `InvalidValue("Lapack GESDD (info = k)")` | reductions propagate; GESVD nonzero info → default poison/record or raise `InvalidValue` |
| `check_finite` equivalent | none | none | none (only `linalg_check_info` for solver info) |
| square/rank validation | solve: square/rank enforced; norm: rank ≥2 enforced | same | same |
| finite float dtypes | f32/f64/c32/c64 | f32/f64/c32/c64 | f32/f64/c32/c64 |

## 6. External reference summary (provable deltas)

- **NumPy 2.5.2**: `solve` uses `b.ndim == 1` vector rule (`_linalg.py:455`); `matrix_norm` always last two axes (`:3493`); `vector_norm` axis int/tuple/None (`:3502`, body `:3561–3592`); norm accepts `'f'`/`'fro'`/`None` (`:2758,2841`); empty behavior as §5.3; singular solve raises `LinAlgError`.
- **SciPy**: `solve` structure detection/leading batches/`check_finite`/`LinAlgWarning`/`LinAlgError` (`_basic.py:61–62,216–268`); `solve_triangular` 2-D only, upper default, `trans`/`unit_diagonal`/`check_finite`, `trtrs` singular `LinAlgError` (`:293–325,366–404`); `norm` unified with `axis` and `check_finite=True` (`_misc.py:23`).
- **Array API 2025.12**: `solve` (no options; vector iff x2 1-D; batch broadcast; invertibility check implementation-defined; `:707–737`); `matrix_norm` (last two axes, ord set, real output; `:403–461`); `vector_norm` (axis int/tuple/None, ord real numeric incl. 0/negatives/general p; `:895–951`); **no `solve_triangular`** (`spec/2025.12/extensions/linear_algebra_functions.rst:96–118`).
- **LAPACK 3.12.1**: `?GESV` LU partial pivoting, info>0 singular (`sgesv.f:40–46,102–109,166–172`); `?GESDD` info=-4 NaN, info>0 non-convergence (`sgesdd.f:189–190`); `?GESVD` info>0 non-convergence (`sgesvd.f:192`); `?TRSM` has no singular info (`BLAS/SRC/strsm.f:228–248`).
- Deltas the new docs must not blur:
  - Array API parity claim for `solve_triangular` is false (RSTSR extension).
  - "Matches Array API/NumPy" for `solve_general` is only exact on Faer with RowMajor; BLAS/CUDA relative-rank RHS rule and ColMajor axes are deviations.
  - "Matches Array API" for `matrix_norm` is only exact under RowMajor; ColMajor first-two-axes and keepdims placement are deviations.
  - RSTSR's empty norm behavior is deliberately different from NumPy for min-based orders and for negative vector orders; state RSTSR's own rule (0) and optionally the NumPy contrast accurately.
  - RSTSR has no dtype promotion, no `check_finite`, no `axis` for matrix_norm, no builder, no `assume_a`/`trans`/`unit_diagonal`, and no `solve`/`norm` aliases.

## 7. Test inventory (compact)

| File | Tests (line) | Key assertions/goldens |
| --- | --- | --- |
| `rstsr-linalg-traits/tests/test_faer_func/func_f64.rs` | solve: `test_solve_general` 248, `_for_vec` 264, `test_solve_triangular` 280, `_general_nd` 373, `_general_vec_nd` 407, `_triangular_nd` 430, `_general_nd_colmajor` 462, `_general_broadcast` 491, `_triangular_broadcast` 531; norm: `test_matrix_norm` 713, `_nd` 740, `_nd_colmajor` 760, `test_vector_norm` 969, `_axis` 990, `test_norm_empty` 1010 | solve fingerprints `-1951.253447757597` / `-9.120066438800688` / `-2.6133848012216587` / `5.112256818100785`; norm goldens `sqrt(84), 10, 6, 9.123105625617661, 0.8768943743823404, 12, 4`; `sqrt(204)`; 0-D vector norm |
| `rstsr-linalg-traits/tests/test_faer_func/func_c64.rs` | solve 168/184/200; matrix_norm 350; vector_norm 364 | complex fingerprints and norm values (§3.9/§4.9) |
| `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/solve_general.rs` | `test_solve_general` 4, `_for_vec` 20, `_nd` 36 | fingerprints; batched vector `[2,5]`; mutable-growth panic; rank error message |
| `.../func_f64/solve_triangular.rs` | `test_solve_triangular` 4, `_nd` 20, `_nd_col_major` 67 | default Lower, `Upper` overwrite; ColMajor `[5,5,2]` / `[5,2,2]` |
| `.../func_f64/norm.rs` | `test_matrix_norm` 4, `_fingerprint` 34, `_nd` 62, `_nd_colmajor` 82, `_layouts` 106, `test_vector_norm` 210, `_fingerprint` 232, `_axis` 250, `_layouts` 274, `test_norm_empty` 305, `test_norm_overloads` 335 | full order matrix goldens; layouts; empty; overloads |
| `.../func_c64/solve_general.rs`, `solve_triangular.rs`, `norm.rs` | solve_general 4/20; solve_triangular 4; matrix_norm 4/26/56; vector_norm 141/156; norm_empty 175 | complex goldens and layouts |
| CUDA/HIP `crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs` | `entries_serve_f32_and_c32` 161; `solve_entries_are_silent_on_a_singular_factor` 268; `vector_norm_entry_serves_the_orders_and_axes` 284; `entries_own_what_the_cpu_result_owns` 457; `stacked_singular_gesv_reports_its_slot` 1315; `empty_systems_take_the_early_returns` 1417 | f32/c32 cho+solve_triangular; singular triangular silent; norm overloads/errors; allocation counts; GESV poison slot; empty returns |
| CUDA `entry_develop/test_linalg_policy.rs` | `trsm_*` 263–380; `solve_general` policy residual 453–458 | TRSM policy/compute-rule behavior; solve residual in policy test |
| OpenBLAS `tests/mem_probe_solve.rs` | `probe_rss_inplace_solve_triangular` 61, `_solve_general` 107, `_col_major` 148, `_2d` 201 | RSS/peak growth; doc table at `:1–18` |
| OpenBLAS `tests/zero_size/blas3.rs` | `trsm_issue_161_*` 8–58; `trsm_zero_rows` | zero-size TRSM shapes |
| `rstsr/tests/cheatsheet_linalg.rs` | `solve_general_residual` 126, `solve_triangular_residual` 135, `matrix_power_rank_norm` 169 | 2×2 residuals; `matrix_norm(&a)` fro `sqrt(30)`; `vector_norm(&v)` 5; `vector_norm((&v, INFINITY))` 4 |

- Shared f64/c64 bodies are symlinked into CPU BLAS, CUDA, and HIP test crates (e.g. `crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs` includes `norm`, `solve_general`, `solve_triangular`; `crates-device/rstsr-openblas/tests/linalg_func/func_f64/mod.rs` registers the same modules). `crates-device/rstsr-cuda/tests/README.md:169–220` documents the entry-test contract.

## 8. Doc-critical claims checklist (for the L1 writer)

Claims that are safe to make (with citations in code):

- `solve_general((a, b))` is general square `a x = b`; `solve_triangular((a, b))` / `(a, b, uplo)` solves a triangular system; `uplo` defaults to Lower under RowMajor and Upper under ColMajor.
- `a` is never written; `b` is overwritten when owned/mutable and its shape fits; a borrowed `b` produces a fresh solution; faer has one extra accepting form (`a` mutable/owned, `b` borrowed) not present on the other backends.
- `solve_general` is LAPACK `?GESV` on CPU BLAS, `Xgetrf`+`Xgetrs` on CUDA/HIP, and an SVD-based solve on Faer; singular handling differs accordingly (error / NaN-fill+record or raise / silent inf-NaN).
- `solve_triangular` never detects a singular diagonal on any backend; only the selected triangle is used; no `trans`/`diag` options.
- `matrix_norm` reduces the device-order matrix pair (last two RowMajor, first two ColMajor); `vector_norm` reduces explicit axes (or all axes for `None`), independent of order.
- `matrix_norm` orders: Fro, Nuc, 1, -1, 2, -2, inf, -inf (default Fro); any other numeric order is rejected. `vector_norm` orders: 2 default, 1, 0, general p (including negative), ±inf; Fro/Nuc rejected.
- Outputs of both norms are real (`T::Real`), same device; empty inputs return zeros for every order; both run order resolution (and vector axis validation) before the empty short-circuit.
- Both norms accept a single tensor (`&x`, `x.view()`, owned `x`) or `(x, args)`; no builder; no in-place norm; `keepdims` supported; `vector_norm` axes require `AxesIndex<isize>` in an `(ord, axes[, bool])` tuple.
- `matrix_norm`/`vector_norm` only support `f32/f64/c32/c64` and no dtype promotion; `solve_*` likewise.
- `solve_general`/`solve_triangular` batches broadcast; outputs follow device order; `b` vector form: 1-D only on Faer; `rank(b) = rank(a)-1` on CPU BLAS/CUDA/HIP.
- The `_f` variants return `Result`; the suffix-less variants panic via `rstsr_unwrap`.
- Array API 2025.12 has `solve`, `matrix_norm`, `vector_norm` but no `solve_triangular`.

Claims to avoid (or must be qualified):

- "Matches NumPy/Array API exactly" for `solve_general` — false for BLAS/CUDA RHS rule and for ColMajor axes, and no dtype promotion.
- "All backends raise on a singular matrix" for `solve_general` — false on Faer (silent) and default CUDA/HIP (poison, `Ok`); only CPU raises, and CUDA/HIP raise only with `linalg_check_info`.
- "`solve_triangular` raises on a singular diagonal" — false; silent on every backend.
- "`matrix_norm` always reduces the last two axes" — false under ColMajor (first two).
- "`matrix_norm`/`vector_norm` raise on empty inputs like NumPy" — false; RSTSR returns 0 for every order.
- "`\"f\"` is accepted as Frobenius" — false in RSTSR (NumPy accepts it); `"inf"` string is also invalid (use `f64::INFINITY` or `NormOrd::Inf`).
- "`(x, None)` / `()` means default" is true only for the args tuple; `AxesIndex::from(())` is an empty axis list, not `None`.
- "`vector_norm((x, 2, 1))` selects axis 1" — does not compile; axes must be `AxesIndex`.
- "`solve_triangular((a.view_mut(), b.view()))`" — does not compile on CPU BLAS/CUDA/HIP (Faer only).
- "CUDA supports `gesdd`" — not relevant to norms (they ask for `gesvd`), but `gesdd` is `UnImplemented` on CUDA (`ref_impl_blas.rs:818–846`); do not claim `gesdd` parity for SVD-related docs.
- "Empty vector norm is 0 like NumPy" — true for RSTSR, but the reason/NumPy comparison must be stated accurately: NumPy is shape/order-dependent (§5.3).
- "Faer reports a singular solve" — false; only `FaerError` for SVD non-convergence.

## 9. Remaining uncertainties / quick checks for the writer

- `faer_impl/svdvals.rs:14–17` maps faer SVD errors to `FaerError("Faer SVD singular values error: {e:?}")`; confirmed, not tested for norms.
- `blas_impl/norm.rs` vector norm impls carry `DeviceBLAS: LapackDriverAPI<T>` (`:234–241,252–260`); confirmed.
- `rstsr-linalg-traits/src/ref_impl_blas.rs:22` is a different helper's `uplo` default; the solve_triangular default path is via `TRSM::run` (`rstsr-blas-traits/src/blas3/trsm.rs:54–57`) and is to be cited from there, not from `ref_impl_blas.rs:22`.
- `faer_impl/solve_general.rs` / `solve_triangular.rs` have no `same_device` check; the exact behavior of mismatched faer/host devices was not tested and is not documented.
- CUDA/HIP `linalg_check_info` flag defaults to `false` (`crates-device/rstsr-cuda/src/flags.rs:53–59,77`); the raised message is built in `linalg/info.rs:71–107` with backend token `CUDA`/`HIP` (`crates-device/rstsr-cuda/src/backend.rs:64–69`); exact `{i}`/`{v}` formatting was verified from the summary of `info.rs:86–91` but not re-read in this pass — re-read before quoting verbatim.
- `nrhs == 0` behavior of CPU LAPACK `?GESV` and CUDA `Xgetrf` for singular `a`: derived from code paths, not tested for the `[M,0]` case with singular `a`.
- `matrix_norm` ColMajor keepdims shape (placeholder position) is derived from `matrix_out_shape`; only RowMajor keepdims is tested.
- `vector_norm` empty + keepdims shape is derived; only non-keepdims empty shapes are tested.
- `p=0` NaN behavior and `P(±inf)` enum behavior are derived, not tested; keep them out of the main doc contract (or state only the accepted-type rule and the general-p formula).
- `NormOrd::P(f64::INFINITY)` as enum is accepted by `resolve_vector` and goes to the general branch; if the writer wants to state "±inf order", restrict to `f64::INFINITY`/`f64::NEG_INFINITY`/`NormOrd::Inf`/`NegInf` and treat `P(±inf)` as an undocumented edge.
- All line numbers are as of commit `55147886` on `261217/docs-revamp`; a line-number drift is possible if the branch moves.

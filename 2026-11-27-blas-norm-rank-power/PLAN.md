# PLAN — `matrix_norm` / `vector_norm` / `matrix_rank` / `matrix_power` on the BLAS devices

Decisions: `DECISIONS.md` (D1–D15). **Nothing is implemented**, by the
owner's instruction; this plan is the hand-off for when the go is given.
Branch `261127/blas-norm-rank-power` off `main` @ `2a19a51` (rebase first).
One PR, five batches = five commits, each batch ending with its own
verification. **No commit in the rstsr repo until the owner says so**; the PR
is opened on instruction only.

**Shared sources.** The five device crates consume `rstsr-linalg-traits` /
`rstsr-blas-traits` through tracked symlinks: `src/linalg_auto_impl/<fn>.rs`
→ `rstsr-linalg-traits/src/blas_impl/<fn>.rs`, and
`tests/linalg_func/func_{f64,c64}/<fn>.rs` → `rstsr-blas-traits/src/
blas_tests_impl/linalg_func/func_{f64,c64}/<fn>.rs` (per-file symlinks; the
`func_*/mod.rs` files are symlinks too, so one edit there reaches every
device). Per-device work is new symlinks plus `mod` lines in the real
`linalg_auto_impl/mod.rs`. `rt::linalg` globs the linalg-traits prelude, so
the `rstsr` facade needs no code edit. Inside a `blas_impl/*.rs` file,
`crate::` is the **device crate** (`use crate::DeviceBLAS;` resolves to its
`pub(crate) use DeviceX as DeviceBLAS;`); the stack helpers and `ref_impl_*`
come from `rstsr_linalg_traits::prelude_dev::*`, a sibling entry from
`super::<entry>::blas_impl_<entry>_f`.

**Reading order for the implementer.** `DECISIONS.md`; this file; the
templates: `rstsr-linalg-traits/src/faer_impl/{norm, matrix_rank,
matrix_power}.rs` (the bodies to port), `src/blas_impl/{svdvals, inv,
pinv, det}.rs` (the entry shape, `TensorReference` handling, the stack
loop), `src/stack.rs` (`StackLayout`, `stack_split_shape`, `stack_shape`),
`src/ref_impl_blas.rs` (`ref_impl_svd_simple_f`, `ref_impl_inv_f`),
`rstsr-core/src/tensor/tensor_mutable.rs` (`TensorMutable` variants,
`clone_to_mut`), `rstsr-blas-traits/src/util/util_error.rs`
(`map_lapack_info`); tests: `rstsr-linalg-traits/tests/test_faer_func/
func_f64.rs:630–1041` (the suite to port) and
`blas_tests_impl/linalg_func/func_f64/{svdvals, pinv}.rs` (the BLAS test
shape, `stack_tensor`); NumPy `numpy/linalg/_linalg.py` (`norm`,
`matrix_rank`, `matrix_power`) under `~/Git-Others/numpy`.

## B0 — branch

```bash
cd ~/rstsr_pack/rstsr
git checkout main && git pull --ff-only origin main            # >= 2a19a51; note the hash
git checkout -b 261127/blas-norm-rank-power
git status --short                                             # expect empty
```

## B1 — `blas_impl/norm.rs` (`matrix_norm` + `vector_norm`) + device wiring — commit 1

Port of `faer_impl/norm.rs`, minus `NormReal`, `matrix_out_shape` kept.

- `pub fn blas_impl_matrix_norm_f<T>(a: TensorView<'_, T, DeviceBLAS, IxD>,
  ord: NormOrd, keepdims: bool) -> Result<Tensor<T::Real, DeviceBLAS, IxD>>`
  — `T: BlasFloat`; `DeviceBLAS: LapackDriverAPI<T> +
  DeviceCreationAnyAPI<T::Real> + OpAssignArbitaryAPI<T::Real, Ix1, Ix1> +
  OpAssignAPI<T::Real, Ix1> + OpAssignArbitaryAPI<T, IxD, IxD> +
  OpAssignAPI<T, IxD>` (the `blas_impl_svdvals_f` set) plus the reduction /
  elementwise families the body uses (D3). Body, in order: `ord =
  ord.resolve_matrix()?` **first** (a bad order errors on an empty input);
  `order = device.default_order()`; `let (batch_shape, inner) =
  stack_split_shape(a.shape(), 2, order)?; let [m, n] = [inner[0],
  inner[1]];`; empty short-circuit (`m == 0 || n == 0 ||
  batch_shape.contains(&0)`) → `zeros_f((matrix_out_shape(..), &device))`;
  then the faer `match ord` verbatim, with the SVD arms calling
  `blas_impl_svdvals_f(a.into())?` (the `TensorView` converts into the
  `TensorReference` by `From`; each arm moves `a` separately, as in faer).
  No `with_parallel` (D6).
- `pub fn blas_impl_vector_norm_f<T>(a: TensorView<'_, T, DeviceBLAS, IxD>,
  ord: NormOrd, axes: AxesIndex<isize>, keepdims: bool) ->
  Result<Tensor<T::Real, DeviceBLAS, IxD>>` — same bounds plus `T::Real:
  Float + FromPrimitive` (`from_f64`). Body = the faer one verbatim
  (`resolve_vector`, `normalize_axes_index` before the empty short-circuit,
  the `p` dispatch, the `InvalidValue` for an unrepresentable `p`).
- Tables, the faer set with `DeviceBLAS` for `DeviceFaer` and `Tensor<T::Real,
  DeviceBLAS, IxD>` for `Out`: `MatrixNormAPI<DeviceBLAS> for Tr` and
  `for (Tr, A)`, `VectorNormAPI<DeviceBLAS> for Tr` and `for (Tr, A)`; `Tr`
  rows `[T, D, R: DataAPI<Data = Vec<T>>] [&TensorAny<R, T, DeviceBLAS, D>]`,
  `[T, D] [TensorView<'_, T, DeviceBLAS, D>]`, `[T, D] [Tensor<T,
  DeviceBLAS, D>]`; `A: TryInto<MatrixNormArgs>` / `TryInto<VectorNormArgs>`,
  `A::Error: Into<Error>`. (`duplicate_item` rules: cells in brackets, no
  local named like an item, nothing to substitute inside string literals.)
- `///` doc on both functions: one-sentence title, then the matrix-axes /
  orders / `keepdims` / empty-input paragraphs (D14); a short `//!` module
  doc mirroring the faer one, ending with the empty-input divergence.
- Device wiring ×5:

  ```bash
  for d in openblas mkl blis aocl kml; do
    ln -s ../../../../rstsr-linalg-traits/src/blas_impl/norm.rs \
        crates-device/rstsr-$d/src/linalg_auto_impl/norm.rs
  done
  # then add `pub mod norm;` to the five real linalg_auto_impl/mod.rs (cargo fmt sorts it)
  ```

Verify:

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1
cargo check -p rstsr-linalg-traits
for d in rstsr-openblas rstsr-mkl rstsr-blis rstsr-aocl rstsr-kml; do cargo check -p $d --all-targets --features "rstsr/backtrace"; done
# the svdvals subset (the entry norm.rs now calls) stays green; the norm tests arrive in B4
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 svdvals
```

Commit 1: `rstsr-linalg-traits: add matrix_norm and vector_norm entries for the BLAS devices`.

## B2 — `blas_impl/matrix_rank.rs` + `blas_impl/matrix_power.rs` + device wiring — commit 2

`blas_impl/matrix_rank.rs` — port of `faer_impl/matrix_rank.rs`:

- `pub fn blas_impl_matrix_rank_f<T>(a: TensorView<'_, T, DeviceBLAS, IxD>,
  rtol: MatrixRankRtol<T::Real, DeviceBLAS>) -> Result<Tensor<usize,
  DeviceBLAS, IxD>>` — `T: BlasFloat`, `T::Real: Float + FromPrimitive`;
  `DeviceBLAS: LapackDriverAPI<T> + DeviceCreationAnyAPI<T::Real> +
  DeviceCreationAnyAPI<usize> + DeviceAPI<bool> + DeviceAPI<usize> +
  OpSumBoolAPI<IxD> + OpAssignArbitaryAPI<T::Real, IxD, IxD> +
  OpAssignAPI<T::Real, IxD> + <the svdvals set for T>` (D3). Body = faer
  verbatim with `stack_split_shape` for `batch_and_matrix_shape` and
  `blas_impl_svdvals_f(a.into())?` for the SVD; the mask count is
  `greater_f(&s, &tol)?.sum_with_args_f((k_ax, false))` → `Tensor<usize, ..>`
  (`TensorSumBoolAPI`). The `Array` branch keeps `into_broadcast_f` +
  `into_shape_f(stack_shape(&batch_shape, &[1], order))`.
- Tables: `MatrixRankAPI<DeviceBLAS> for Tr` and `for (Tr, A)`, `A:
  TryInto<MatrixRankRtol<T::Real, DeviceBLAS>>`, `Out = Tensor<usize,
  DeviceBLAS, IxD>`, the three read-only rows.

`blas_impl/matrix_power.rs` — port of `faer_impl/matrix_power.rs` on the
`inv` mechanics (D8):

```rust
use super::inv::blas_impl_inv_f;

pub fn blas_impl_matrix_power_f<T>(
    a: TensorReference<'_, T, DeviceBLAS, IxD>,
    n: isize,
) -> Result<TensorMutable<'_, T, DeviceBLAS, IxD>>
where
    T: BlasFloat,
    DeviceBLAS: LapackDriverAPI<T> + DeviceCreationAnyAPI<T> + DeviceCreationNumAPI<T>
        + OpAssignArbitaryAPI<T, Ix2, Ix2> + OpAssignAPI<T, Ix2>       // eye per slice
        + OpAssignArbitaryAPI<T, IxD, IxD> + OpAssignAPI<T, IxD>,
{
    let device = a.device().clone();
    let order = device.default_order();
    let stack = StackLayout::new(a.layout(), 2, order)?;
    let inner = stack.inner_shape();
    rstsr_assert_eq!(inner[0], inner[1], InvalidLayout,
        "matrix_power: the matrix must be square, got {}x{}", inner[0], inner[1])?;

    let mut converted = overwritable_convert_with_order(a, order)?;
    let converted_stack = StackLayout::new(converted.view().layout(), 2, order)?;

    if n == 0 {
        // identity per slice, written into the converted buffer
        let eye: Tensor<T, DeviceBLAS, Ix2> = eye_f((inner[0], &device))?.into_dim::<Ix2>();
        for i in 0..stack.len() {
            stack_slice_at_mut(converted.view_mut(), &converted_stack, i)?
                .into_dim::<Ix2>().assign_f(eye.view())?;
        }
        return Ok(converted);
    }
    if n < 0 {
        // in place: an in-order mutable input is inverted in its own buffer,
        // an off-order one in its ToBeCloned work buffer (clone_to_mut is a no-op there)
        blas_impl_inv_f(converted.view_mut().into())?.clone_to_mut();
    }
    let e = n.unsigned_abs();
    if e == 1 {
        return Ok(converted);
    }
    // the faer squaring body (shortcuts 2, 3; LSB->MSB above), reading `converted.view()`
    let result: Tensor<T, DeviceBLAS, IxD> = power_of(converted.view(), e)?;
    converted.view_mut().assign_f(result.view())?;
    Ok(converted)
}
```

- `power_of(base: TensorView<'_, T, DeviceBLAS, IxD>, e: usize) ->
  Result<Tensor<T, DeviceBLAS, IxD>>` (private): `2 => matmul_f(&base,
  &base)`, `3 => matmul_f(&matmul_f(&base, &base)?, &base)`, otherwise
  `let mut z = base.to_owned();` and the faer loop (`z` squared, set bits
  accumulated into `result`, `e >>= 1`, the final square skipped). If
  `&TensorView` does not satisfy `TensorViewAPI`, pass `base.clone()`-free
  views by value (`converted.view()` twice) — never gather more than once.
- Tables (the `inv.rs` set with the `(Tr, isize)` receiver):
  - read-only rows (`&TensorAny`, `TensorView`, `Tensor`) → `Out = Tensor<T,
    DeviceBLAS, D>`: `blas_impl_matrix_power_f(a.view().to_dyn().into(),
    n)?.into_owned().into_dim::<D>()`;
  - consuming rows (`['a, T, D] [TensorMut<'a, T, DeviceBLAS, D>]`, `[T, D]
    [Tensor<T, DeviceBLAS, D>]`) → `Out = Tr`: `let mut a = self; let
    result = blas_impl_matrix_power_f(a.view_mut().into_dim::<IxD>().into(),
    n)?; result.clone_to_mut(); Ok(a)`.
- `///` docs (D14); the `//!` module doc carries the D7 sentence (singular
  base with `n < 0` → `InvalidValue` from `GETRF`, where faer returns NaN
  and NumPy raises) and the D8 consumption rule.
- Device wiring ×5: symlinks `matrix_rank.rs` and `matrix_power.rs` as in
  B1; `pub mod matrix_power; pub mod matrix_rank;` in the five `mod.rs`.

Verify:

```bash
cargo check -p rstsr-linalg-traits
for d in rstsr-openblas rstsr-mkl rstsr-blis rstsr-aocl rstsr-kml; do cargo check -p $d --all-targets --features "rstsr/backtrace"; done
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace openmp ilp64"
cargo check -p rstsr-openblas --all-targets --features "rstsr/backtrace lapacke"
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 inv          # unchanged
```

Commit 2: `rstsr-linalg-traits: add matrix_rank and matrix_power entries for the BLAS devices`.

## B3 — the two order-notice doc fixes — commit 3

- `src/traits_def.rs`, `MatrixRankRtol` rustdoc ("Order notice"): "The
  input's two matrix axes are its *trailing* axes under a row-major device
  but its *leading* axes under a column-major one"; keep the rest (the
  NumPy trailing alignment sentence is already right). Load
  `api-doc-conventions` before editing.
- `src/faer_impl/matrix_rank.rs` module doc, second paragraph: the same
  correction ("**trailing** axes under a row-major device and its
  **leading** axes under a column-major one").
- No code change; `cargo test -p rstsr-linalg-traits --features faer` stays
  green (doc only).

Commit 3: `rstsr-linalg-traits (docs): correct the matrix-axes order notice of matrix_rank`.

## B4 — tests and validators (`rstsr-blas-traits/src/blas_tests_impl/`) — commit 4

New `linalg_func/func_f64/{norm, matrix_rank, matrix_power}.rs` and
`func_c64/{norm, matrix_rank, matrix_power}.rs`; `mod` lines in the two
shared `mod.rs`; per-file symlinks in the five `tests/linalg_func/func_*/`:

```bash
for d in openblas mkl blis aocl kml; do for t in f64 c64; do for f in norm matrix_rank matrix_power; do
  ln -s ../../../../../rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_$t/$f.rs \
      crates-device/rstsr-$d/tests/linalg_func/func_$t/$f.rs
done; done; done
```

`use super::*;` only (the `mod.rs` gives `DeviceBLAS`, the prelude,
`fingerprint`, `get_vec`, `stacked`, `stack_tensor`; c64 adds `c64!`).
Absolute assertions where the value is known, explicit `(rtol, atol)`
pairs for `allclose`.

- `func_f64/norm.rs`:
  - `test_matrix_norm` — NumPy's 2×2 goldens `[[1, 3], [5, 7]]` (`fro` √84,
    `nuc` 10, `1` 10, `-1` 6, `2` 9.123105625617661, `-2` 0.8768943743823404,
    `inf` 12, `-inf` 4), default = `fro`, `keepdims` shape `[1, 1]`, orders
    `0` / `3` / `"nofro"` → `is_err()` (ported).
  - `test_matrix_norm_fingerprint` — 1024×1024 `a_raw`: `fro`, `1`, `-1`,
    `inf`, `-inf` (five reductions); 256×256 leading block: `nuc`, `2`, `-2`
    (three GESDD calls); NumPy values, house `1e-8`.
  - `test_matrix_norm_nd`, `test_matrix_norm_nd_colmajor` — the stack
    `[a; 2a]` exact values, shapes, `keepdims` (ported; col-major fixture
    built C-order + `to_contig_f(ColMajor)`).
  - `test_matrix_norm_layouts` — `stack_tensor(.., stored)` for device
    order × storage order × {contiguous, strided slice of a wider buffer};
    every order agrees with the per-slot 2-D call (`1e-12`), which exercises
    `blas_impl_svdvals_f`'s gather on off-order and strided input.
  - `test_vector_norm`, `test_vector_norm_axis` — NumPy `[1, 2, 3, 4]`
    goldens (`2` √30, `1` 10, `0` 4, `-1` 12/25, `-2` (205/144)^-½, `3`
    100^⅓, `inf` 4, `-inf` 1), `'fro'` / `'nuc'` rejected; `arange(9)`
    axis 0 (√45, √66, √93), `AxesIndex::None`, `keepdims` (ported).
  - `test_vector_norm_fingerprint` — 1024×1024 flattened: `2`, `1`, `inf`,
    `-inf`, `3`.
  - `test_vector_norm_layouts` — axis 1 of a `(4, 8)` buffer sliced to
    `(4, 4, 2)`-stride input, both device orders; parity with the
    contiguous call.
  - `test_norm_empty` — every order of an empty matrix / vector → `0`,
    empty batch → empty output (ported).
  - `test_norm_overloads` — 4×4 / length-4 inputs: `&t`, `t.view()`, `t`
    × {bare, `"fro"`, `2`, `2.0`, `INFINITY`, `("fro", true)`, `true`,
    `MatrixNormArgs::default()`, `"nofro"` → err} and {bare, `2`, `(2,
    AxesIndex::Val(0))`, `(2, AxesIndex::Val(0), true)`, `(NormOrd::None,
    AxesIndex::None, true)`, `(2, AxesIndex::Val(5))` → err, `"fro"` →
    err}; result shapes `[]` / `[1, 1]` / `[4]` / `[4, 1]`; a 1-D input to
    `matrix_norm` and a 0-D input to `vector_norm` → `InvalidLayout`.
- `func_f64/matrix_rank.rs`: `test_matrix_rank` (full rank, rank 1, zero,
  rectangular; `()`, `None`, the args default, bare `f64` scalar, 0-d
  tensor `rtol`; ported), `test_matrix_rank_numpy` (eye, deficient, zeros,
  stacked `[3, 4, 0]`, exact dependency; ported), `test_matrix_rank_empty`
  and `test_matrix_rank_empty_validates_rtol` (ported),
  `test_matrix_rank_tolerance` (`diag(1, 1, 1, 1e-8)` with `0.99e-8` → 4
  and `1.01e-8` → 3; ported), `test_matrix_rank_nd` +
  `test_matrix_rank_colmajor` (per-matrix `rtol` array; ported),
  `test_matrix_rank_rtol_device_mismatch` (row-major input, col-major
  `rtol` → `is_err()` — `same_device` compares thread count and order),
  `test_matrix_rank_layouts` (the `stack_tensor` cells + strided; the
  `rtol` array broadcast in both device orders),
  `test_matrix_rank_fingerprint` (1024×512 → `512`),
  `test_matrix_rank_overloads`.
- `func_f64/matrix_power.rs`: `test_matrix_power` (the faer 4×4 exponent
  fingerprints `n ∈ {0, 1, 2, 3, 5, -1, -2}` and `n = 0` `allclose` to the
  identity; ported), `test_matrix_power_fingerprint` (1024×1024: `n = 2`
  → `fp(a @ a)`, `n = -1` → `143.39005577037764` = the `inv` test's
  constant, `n = 1` → `191.28900005103065` = `fp(a)`, `n = 0` → identity
  fingerprint `fp(eye(1024))`), `test_matrix_power_nd` +
  `test_matrix_power_nd_colmajor` (per-slot parity for `n ∈ {0, 2, 5, -1}`;
  ported), `test_matrix_power_layouts` (`stack_tensor` cells + strided),
  `test_matrix_power_inplace` (owned and `view_mut()`: the result is in
  the same storage — `raw().as_ptr()` unchanged — for an in-order buffer;
  an off-order `view_mut()` gets the write-back; `a.view()` leaves `a`
  intact), `test_matrix_power_singular_negative` (`[[1, 2], [2, 4]]`:
  `n = -1` / `-2` → `is_err()` with `InvalidValue`; `n = 0` / `2` succeed;
  `[[1, 2], [2, 4 + 1e-10]]` with `n = -1` is `Ok`), `test_matrix_power_
  errors_zero` (non-square → `InvalidLayout`, 1-D input → err, `(0, 0)` →
  shape `[0, 0]`, empty batch `(0, 2, 2)` → shape `[0, 2, 2]`),
  `test_matrix_power_overloads` (four input kinds × `n ∈ {0, 1, 2, -1}`,
  result types).
- `func_c64/*`: the mirror with complex fixtures (`c64!`): `norm.rs`
  (all orders on a complex 2×2 whose goldens come from the validator; nd +
  col-major; layouts; `fro` at 1024², `nuc` at 256²),
  `matrix_rank.rs` (Hermitian and non-Hermitian rank-1 / full-rank cases,
  `rtol` array, col-major, 256×128 → full rank), `matrix_power.rs`
  (complex 4×4 exponents, nd, in-place, singular `[[1, 2], [2, 4]] +
  0i`, `(1+i)·I` even powers). c64 has its own `stacked` / `stack_tensor`.
- Validators: append `# ### matrix_norm`, `# ### vector_norm`, `# ###
  matrix_rank`, `# ### matrix_power` to `func_validation_f64.py` (after
  the cho sections) with `np.linalg.norm(a, ord)` for the eight matrix
  orders and the five vector orders, `np.linalg.matrix_rank(a512)`,
  `np.linalg.matrix_power(a4, n)` for the seven 4×4 exponents (must print
  the faer constants — same manifest data), `fingerprint(a @ a)`,
  `fingerprint(np.linalg.inv(a))` (must equal `143.39005577037764`),
  `fingerprint(np.eye(1024))`; the c64 twin with the manifest's `a-c64`
  array. Both scripts exit 0; every literal in the tests is copied from a
  script line.

Verify:

```bash
export RSTSR_DEV=1 RUST_BACKTRACE=1
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 --report-time norm
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1 matrix_
LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu cargo test -p rstsr-openblas --features "rstsr/backtrace openmp" \
  --test tests_linalg_func -- --test-threads=1                         # full suite
# lapacke (conda 0.3.34 symlink dir first on LD_LIBRARY_PATH), MKL (MKLROOT, MKL_THREADING_LAYER=GNU), AOCL (AOCL_ROOT + lib_LP64): the new subsets
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py
~/miniconda3/envs/torch/bin/python rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_c64.py
```

Time: per dtype three 256² GESDD (~15 ms each), one 1024×512 GESDD
(~100 ms), one 1024³ GEMM (~20 ms), one GETRF + GETRI at 1024² (~60 ms), the
reductions — under a second of full-size work; the rest is n ≤ 6.

Commit 4: `rstsr-blas-traits: add linalg tests for matrix_norm, vector_norm, matrix_rank and matrix_power`.

## B5 — docs, lint, close-out — commit 5

- `rstsr/src/docs/cheatsheet_linalg.md`: one "DeviceFaer backend notes"
  bullet after the cho bullet (D13) — the four entries are on the BLAS
  devices too; `matrix_power` consumes an owned / mutable input in place
  (pass `a.view()` to keep it) and **errors** on a singular base with
  `n < 0`, where faer returns NaN (NumPy raises).
- Lint / docs:

  ```bash
  cargo fmt --all -- --check
  cargo clippy -p rstsr-blas-traits   --all-targets -- -D warnings
  cargo clippy -p rstsr-linalg-traits --all-targets -- -D warnings
  cargo clippy -p rstsr-linalg-traits --all-targets --features faer -- -D warnings
  cargo clippy -p rstsr-openblas      --all-targets --features "rstsr/backtrace openmp" -- -D warnings
  cargo clippy -p rstsr-mkl           --all-targets --features "rstsr/backtrace" -- -D warnings
  cargo clippy -p rstsr               --all-targets --features "rstsr/backtrace row_major linalg" -- -D warnings
  cargo doc --no-deps -p rstsr --features linalg
  cargo test -p rstsr --features linalg --test cheatsheet_linalg
  cargo test -p rstsr-linalg-traits --features faer                 # the faer suite, doc-only change
  ```

  (`clippy --all-targets` stops at the first failing target: fix
  `tests_linalg_func` lints before `tests_driver_impl` ones show.)
- Close-out here: `README.md` (what landed, the verification matrix,
  deviations, gotchas), `.claude/memory/rstsr-blas-norm-rank-power.md` +
  index line; commit this repository.

Commit 5: `rstsr: document the norm, rank and power entries in the linalg notes`.

## Risk register

- **`test_matrix_rank_tolerance`** (`diag(1, 1, 1, 1e-8)`, margins ±1 %):
  GESDD on a diagonal input should return `1e-8` to the last ulp, but a
  backend that wobbles would flip the count. If one does, widen the margins
  (0.9 / 1.1) rather than special-casing a device, and record it.
- **Fingerprint magnitudes**: `fp(a @ a)` is O(1e4), the norm values
  O(1e2–1e4); the house `1e-8` is absolute. Backends differ at the 1e-15
  *relative* level, so expect ≤ 1e-10 absolute everywhere; if a single
  `nuc` case exceeds `1e-8` on one library, give that case a relative
  `1e-10` and say so in the README.
- **`matrix_power` borrows**: `blas_impl_inv_f(converted.view_mut().into())?
  .clone_to_mut()` is the `inv.rs` consuming-overload shape; the temporary
  `TensorMut` borrows `converted` for the statement only. If the borrow
  checker objects, bind the view (`let v = converted.view_mut(); let r =
  blas_impl_inv_f(v.into())?; r.clone_to_mut();`) — never `into_owned()`
  before the write-back, that drops the `ToBeCloned` handle.
- **`matmul_f` operands**: `impl TensorViewAPI` — `&Tensor` is known to
  work (faer passes `&base`); for the first squaring read `converted.view()`
  by value twice if `&TensorView` does not implement the trait.
- **ColMajor fixtures**: `asarray` consumes the Vec in memory order — build
  C-order and `to_contig_f(order)` / `stack_tensor(.., stored)`; never
  relabel the same bytes with the other layout flag.
- **`allclose`**: `Some(t)` is rtol with atol 1e-8 — pass `(rtol, atol)`.
- **Empty and short operands**: `(0, 0)`, `(3, 0, 5)`, `(0, 2, 2)` take the
  empty short-circuits and the `len() == 0` stack loops, never a LAPACK
  call. `StackLayout::new` / `stack_split_shape` is the ndim guard — run it
  first, before `overwritable_convert_with_order`, so a 1-D input errors
  with `InvalidLayout` before any buffer is allocated.
- **A mutable input may be consumed once**: each in-place test call takes a
  fresh `clone()`.
- **`/tmp` quota**: `TMPDIR=$HOME/.cache/tmp-cargo` if the quota bites.
- **`main` moved during the survey** (`1c9ae54` → `2a19a51`): rebase B0 and
  re-run the five-device `cargo check` before opening the PR.

## Verification checklist (all before the PR)

1. B1: `cargo check` clean on linalg-traits and the five devices
   (`openmp`, `ilp64`, `lapacke` variants for OpenBLAS); `svdvals` tests
   unchanged.
2. B2: same; `inv` tests unchanged; `power_of` reads views (one gather at
   most, only for `|n| ≥ 4`).
3. B3: `cargo test -p rstsr-linalg-traits --features faer` green.
4. B4: new subsets green on OpenBLAS `lapack` **and** `lapacke`, MKL, AOCL;
   full linalg suite green on OpenBLAS; both validators exit 0; the 4×4
   exponent constants printed by the script equal the faer ones.
5. B5: fmt / clippy (`-D warnings`, five crates) / doc / cheatsheet test
   clean; `README.md` records the verification matrix.
6. PR: title per D11, `pr-writeup` body, singular-`inv` divergence in
   Changes, no performance claim; pushed to `ajz34`, opened against
   `RESTGroup/rstsr` `main` — on the owner's word.

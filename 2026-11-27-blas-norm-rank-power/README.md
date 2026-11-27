# `matrix_norm` / `vector_norm` / `matrix_rank` / `matrix_power` on the BLAS devices

Planned 2026-11-27 (Asia/Shanghai). rstsr base `2a19a51` (`main`: cho_factor /
cho_solve #174; it advanced from `1c9ae54` to `2a19a51` *during* the survey,
so `main` is live — rebase before the PR). **Nothing is implemented, by the
owner's instruction** ("Not start now"): decisions in `DECISIONS.md` (D1–D15),
hand-off plan in `PLAN.md` (B0–B5). No grill was run — three design questions
were asked inline; the answers are transcribed in `DECISIONS.md`.

## Why this one is easy

All four entries are composition over primitives the BLAS devices already
carry. Nothing numerical is new: no LAPACK translation, no FFI, no driver
change, no `rstsr-blas-traits` edit.

| entry | needs on the device | already there |
|--|--|--|
| `vector_norm` | core ops only: `abs`, `sign`, `pow`, `sum`, `max`, `min`, `l2_norm` | `rayon_auto_impl/reduction.rs` (`OpSumBoolAPI` too) |
| `matrix_norm` | the above + `svdvals` for `2` / `-2` / `'nuc'` | `blas_impl/svdvals.rs` → GESDD with `compute_uv = false` |
| `matrix_rank` | `svdvals` + `max`, `greater`, bool-sum → `usize`, `mapv` | `OpSumBoolAPI<D>`, `DeviceCreationAnyAPI<T>` is generic over `T` |
| `matrix_power` | `inv`, batched `matmul`, `eye`, `zeros` | `blas_impl/inv.rs` (GETRF + GETRI), `matmul.rs` (gemm per slice, ColMajor by axis reversal) |

KML already symlinks `svdvals.rs` and `inv.rs` (it only lacks `eigvalsh`), so
all five backends get all four entries through the same shared trees.

## Findings worth keeping

- **The faer glue is ~85 % device-agnostic.** `faer_impl/norm.rs` (304 lines)
  and `faer_impl/matrix_rank.rs` (144) are core reductions over one
  device call (`faer_impl_svdvals_f`). The port swaps that one call for
  `blas_impl_svdvals_f`, replaces `batch_and_matrix_shape` by
  `stack_split_shape`, and drops `with_parallel` (the `ref_impl_*` routines
  apply `with_blas_num_threads` themselves).
- **Singular base, negative exponent — a real device divergence.** faer's
  `inv` does not screen singularity, so `matrix_power(a, -1)` returns NaN
  there. On BLAS, `GETRF` reports `info > 0` on an exact zero pivot and
  `map_lapack_info` turns that into `Err(InvalidValue)`; NumPy raises
  `LinAlgError`. Decided: keep the BLAS behavior (D7), document it, test it.
  `[[1, 2], [2, 4]]` is a deterministic case: partial pivoting gives
  `U(2, 2) = 4 − 2·2 = 0` exactly.
- **`NormReal` cannot be reused.** It lives in `faer_impl::norm` (faer
  feature), is not exported, and carries faer's `ComplexField` bound. The BLAS
  side uses `T: BlasFloat` with `TR = T::Real` (+ `Float`, `FromPrimitive`
  where the body needs them), the `pinv.rs` shape. `BlasFloat` is also
  implemented for f16 / bf16, but `LapackDriverAPI<T>` is not — so the four
  entries are f32 / f64 / c32 / c64, like every sibling and like faer.
- **Doc bug found on the way (to fix en route, D10).** The "Order notice" of
  `MatrixRankRtol` (`rstsr-linalg-traits/src/traits_def.rs:1036–1043`) and
  the module doc of `faer_impl/matrix_rank.rs:12–16` say the matrix axes are
  *leading* under a row-major device. The code (`batch_and_matrix_shape`,
  `stack_split_shape`), the `norm.rs` doc, the notice's own third sentence
  and the col-major tests all say the opposite (trailing under row-major,
  leading under col-major).
- **`same_device` compares thread count + default order** on the BLAS
  devices, so the faer `rtol` device-mismatch test (a row-major input, a
  col-major `rtol`) ports unchanged — no "cannot type-check" problem here.
- No doc page claims the four are faer-only: the extension table already
  lists them as `Y` without a device note, and the cheat sheet only carries
  BLAS-only bullets. The docs batch is one backend-notes bullet.

## Gotchas the implementer inherits (from the sibling campaigns)

- ColMajor fixtures: `rt::asarray((v, shape, device))` consumes `v` in
  **memory order**, so build C-order and `to_contig_f(order)` —
  `stack_tensor(.., stored)` already does; slot data at the C-order positions
  of `stacked(batch, inner, order)`.
- `rt::allclose(a, b, Some(t))` sets **rtol** (atol stays 1e-8); pass an
  explicit `(rtol, atol)` pair or write absolute assertions.
- `TensorMutable::ToBeCloned(view, buffer)`: compute in `.view_mut()` (the
  buffer), finalize with `clone_to_mut()` — the only write-back. The
  `matrix_power` flow (D8) is built on exactly this.
- BLAS test size policy: 256 / 1024 only for fingerprints, one full-size
  call each; everything else at n ≤ 6. Docstring titles stay one sentence.
  No `D<n>` ids in rstsr code.

## Follow-ups recorded

- BLAS-1 `?nrm2` / `?asum` / `?iamax` and `?lange` for contiguous inputs
  (faer does not accelerate the norms either; `svdvals` already skips U / Vᴴ).
- Consolidating the faer / BLAS norm + rank glue into one device-generic
  helper (rejected for this PR, D2).
- A Hermitian fast path for `matrix_rank` (NumPy has one; neither device does).

## Delivery state

Implemented 2026-11-27 (Asia/Shanghai) on rstsr branch
`261127/blas-norm-rank-power` off `main` @ `2a19a51`; five commits, **not
pushed** (fork remote `ajz34`; PR against `RESTGroup/rstsr` `main` on the
owner's word only).

| commit | content |
|--|--|
| `a729ed7` | `rstsr-linalg-traits`: `blas_impl/norm.rs` (both norms) + 10 device symlinks + `mod.rs` lines |
| `1c3d511` | `rstsr-linalg-traits`: `blas_impl/{matrix_rank, matrix_power}.rs` + 10 device symlinks |
| `9e3bc22` | `rstsr-linalg-traits (docs)`: the two inverted order-notice fixes |
| `ea1c43c` | `rstsr-blas-traits`: 49 linalg tests + validator sections + 30 test symlinks |
| `84e04f6` | `rstsr`: the cheatsheet backend-notes bullet + lint fixes |

## Verification matrix (all green)

| gate | result |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | new subsets **49/49**, full linalg suite **245/245** (196 + 49) |
| OpenBLAS `lapacke` (conda 0.3.34) | new subsets 49/49 |
| MKL 2026.1 | new subsets 49/49 |
| AOCL 5.3.0 | new subsets 49/49 |
| BLIS / KML | `cargo check --all-targets` clean |
| OpenBLAS `ilp64` | `cargo check --all-targets` clean |
| faer suite (`rstsr-linalg-traits --test mod`, feature `faer`) | 70/70 (doc-only change) |
| Validators | `func_validation_{f64,c64}.py` exit 0 |
| fmt / clippy `-D warnings` / doc / cheatsheet test | clean (blas-traits, linalg-traits ±faer, five devices, facade) |

## Gotchas found while implementing (for the next implementer)

- **Device-op trait bounds must pin associated types.** The core reductions
  and elementwise ops return `Tensor<B::TOut, B, IxD>` over
  `Storage<DataOwned<B::Raw>, ..>`; for a generic `T: BlasFloat` those do not
  normalize against `DeviceBLAS`. The working form (see `blas_impl/norm.rs`):
  declare `DeviceAPI<T::Real, Raw = Vec<T::Real>>` plus each op trait with
  `TOut = ..` — `OpL2NormAPI<T, IxD, TOut = T::Real>`,
  `OpSumAPI<T::Real, IxD, TOut = T::Real>`, `OpPowAPI<T::Real, T::Real, IxD,
  TOut = T::Real>` … Note the two trait families: arithmetic binaries carry
  the output as a generic (`OpMulAPI<TA, TB, TC, D>`), the duplicate-generated
  ones carry `type TOut` (`OpPowAPI`, `OpGreaterAPI`, `OpAbsAPI`).
- **Stacked col-device tests index the batch axis by its position**: under
  RowMajor the batch leads (`nd.i(k)`), under ColMajor it trails
  (`nd.i((.., .., k))`). The first layouts draft indexed rows of slot 0
  instead of slots.
- **`stack_tensor` data is C-order of the logical stacked shape**: for a
  ColMajor-order stack the slots must be placed at position
  `r·n_cols·n_batch + c·n_batch + k`, not slot-major (the cho-factor gotcha,
  now re-learned in the norm/rank/power layouts tests). The `full` suite's
  `nd_colmajor` tests avoid it by `asarray` with a plain shape (device-order
  fill).
- **`rt::eye` needs a result-type annotation** (`let eye: Tensor<T, B, Ix2> =
  rt::eye((4, &device)).into_dim::<Ix2>()`) — the dispatch marker `Inp` does
  not infer from the argument tuple alone.
- **`allclose` args are a bare tuple** `(rtol, atol)`, not `Some((rtol,
  atol))` — `IsCloseArgs` has no `From<Option<(f64, f64)>>`.
- An in-place raised input cannot be asserted twice against the same
  `expected`: the second `view_mut()` call squares the already-squared data
  (the overloads test compares the second call against `a⁴`).
- Reduction-sum fingerprints over 1e6 elements fold in a different order than
  NumPy's pairwise summation — the large sums (vector `1`, `fro`) carry a
  `1e-6` tolerance; singular-value-based goldens stay at the house `1e-8`.
- Clippy `-D warnings` rejects `vec![c64!(0.0); 0]` (macro in a zero-length
  repeat) — use `Vec::<c64>::new()`.

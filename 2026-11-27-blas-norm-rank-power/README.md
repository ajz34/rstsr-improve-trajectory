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

Not started. Branch to create on the go: `261127/blas-norm-rank-power` off
`main`; one PR, five commits (B1–B5 of `PLAN.md`); fork remote `ajz34`.

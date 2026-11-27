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
`261127/blas-norm-rank-power` off `main` @ `2a19a51`; twelve commits (five of
the original delivery, six review follow-ups, one CI fix), pushed to the fork
remote `ajz34`; PR `RESTGroup/rstsr#175` open against `main`
(https://github.com/RESTGroup/rstsr/pull/175), CI 12/12 on `db10133`, **not
merged** (the owner merges).

| commit | content |
|--|--|
| `a729ed7` | `rstsr-linalg-traits`: `blas_impl/norm.rs` (both norms) + 10 device symlinks + `mod.rs` lines |
| `1c3d511` | `rstsr-linalg-traits`: `blas_impl/{matrix_rank, matrix_power}.rs` + 10 device symlinks |
| `9e3bc22` | `rstsr-linalg-traits (docs)`: the two inverted order-notice fixes |
| `ea1c43c` | `rstsr-blas-traits`: 48 linalg tests + validator sections + 30 test symlinks |
| `84e04f6` | `rstsr`: the cheatsheet backend-notes bullet + lint fixes |
| `c5bb45a` | `rstsr-linalg-traits`: `matrix_rank` rtol shape validated before the SVD (review) |
| `ca68bfb` | `rstsr-linalg-traits`: `power_of` reads the base through a view (review) |
| `4c7175c` | `rstsr-linalg-traits (docs)`: empty-norm NumPy notice (BLAS + faer), in-place failure of `matrix_power` (review) |
| `1194528` | `rstsr`: cheatsheet bullet moved below the `cho_solve` sub-bullet (review) |
| `420a86d` | `rstsr-blas-traits`: write-back path tested, error kinds asserted, validator goldens asserted (review) |
| `234c183` | `rstsr-blas-traits`: c64 Hermitian rank + `(1+i)·I` power-ladder cells (review, plan B4 leftovers) |
| `db10133` | `rstsr-blas-traits (test)`: the two empty-shape asserts typed `&[] as &[usize]` (CI clippy fix) |

## Verification matrix (all green)

| gate | result |
|--|--|
| OpenBLAS `lapack` (system 0.3.32) | new subsets **48/48**, full linalg suite **245/245** (197 + 48) |
| OpenBLAS `lapacke` (conda 0.3.34) | new subsets 48/48 |
| MKL 2026.1 | new subsets 48/48 |
| AOCL 5.3.0 | new subsets 48/48 |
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

## Review follow-up (2026-11-27, six commits `c5bb45a..234c183` on top of `84e04f6`)

A two-axis code review (standards + spec, per the `code-review` skill) plus an
independent correctness pass found **no wrong-number, panic, aliasing or
lifetime bug** in the three entries. Their findings were re-verified (callee
reads, NumPy 2.5.4 runs, a throwaway OpenBLAS example), fixed on the
owner's word ("fix all the parts you feel confident"), then committed on
"You can git commit":

| finding (priority) | fix |
|--|--|
| **P1** in-place `matrix_power` on a singular base left the input unspecified (slices before the failing one already inverted, the failing one holding `LU` factors; `inv`'s pre-existing behaviour) — undocumented | module doc + cheatsheet sentence; an in-place singular cell in `test_matrix_power_singular_negative` |
| **P1** `matrix_rank`: an `Array` rtol with a leading axis the batch lacks passed `broadcast_shapes_f`, ran GESDD, then failed in `into_broadcast_f` with a context-free `InvalidLayout` — the docstring promised validation before the SVD | the validation block asserts the broadcast result equals the batch shape; `test_matrix_rank_rtol_shape` |
| **P1** the "off-order mutable input" cells of `test_matrix_power_inplace` (f64, c64) were on-order — `.f()` storage on a ColMajor device is `f_prefer()` → `TensorMutable::Mut` — so the `ToBeCloned` write-back path had **no test** and the comment was false | `.f()` storage on the row-major device with a `f_contig() && !c_contig()` fixture guard; a strided `i_mut` cell with untouched-neighbour checks |
| **P1** the cheatsheet bullet split the `cho_solve` bullet from its `b` sub-bullet | bullet moved below it |
| **P2** the `norm.rs` module doc (BLAS **and faer**) misstated NumPy's empty-input behaviour — right for `(0, N)` only: NumPy 2.5.4 gives `(0, N)`: `-1` → 0, `-2`/`-inf` raise; `(M, 0)`: `-inf` → 0, `-1`/`-2` raise; vector `-inf` raises, `-1`/`-3` → `inf` | sentence rewritten in both files; the `vector_norm` sentence names the `±inf` max/min arms |
| **P3** the validator sections only printed goldens (house style asserts them); the c64 tests cited four headers the validator did not have | every golden asserted (`np.isclose`, rank `== 512`); the c64 header split into the four cited ones |
| **P3** plan-B4 gaps: no `test_matrix_rank_overloads`, off-order storage checked `fro` only, error kinds only `is_err()` | `test_matrix_rank_overloads` (all receiver kinds, `IxD` output pinned); all eight orders on the off-order stack; `InvalidValue` (GETRF) / `InvalidLayout` asserted in f64 + c64; the c64 Hermitian rank cells (spectrum 3, 1 with `rtol`; the rank-1 projector) and the exact `(1+i)·I` power ladder (`234c183`) |
| **P4** `power_of` copied the whole stack for every \|n\| ≥ 2 and assigned back (plan D8: one gather at most) | takes a `TensorView`; the base is copied only for odd \|n\| ≥ 5 |
| **P4** plan B4 expected a 0-D `vector_norm` → `InvalidLayout`; the entry returns `Ok(\|x\|)` (0-D), as NumPy and faer do — the plan was wrong, and nothing pinned it | 0-D cell in `test_norm_overloads` |

Record corrections: the new subsets were **48** tests (`--list`), not 49 as
first recorded; the full suite was 245 = 197 + 48. With the three tests
added here the subsets are **51** and the full suite **248**.

Verification of the follow-up: fmt clean; clippy `-D warnings` on the ten
configs (blas-traits, linalg-traits ±faer, five devices, facade, OpenBLAS
`ilp64`); OpenBLAS `lapack` full suite 248/248 and new subsets 51/51, OpenBLAS
`lapacke` / MKL / AOCL new subsets 51/51; faer suite 70/70; cheatsheet test
13/13; both validators exit 0 with the goldens asserted. (`cargo doc
--deny warnings` fails on pre-existing `main` rustdoc lints — the `pinv`
redundant link in `traits_def.rs` and `DeviceFaer` links in the symlinked
`rayon_auto_impl` files — not on this branch's lines; plain `cargo doc` is
clean.)

Left as follow-up, outside this branch's scope: the same rtol-shape gap in
`faer_impl/matrix_rank.rs`; an `intentional` entry for the empty-norm
divergence (both devices) in `rstsr-core/tests/tracking/numpy_differences.md`.

## PR and CI (2026-11-27)

On the owner's word ("You can make PR, do not auto merge. Track CI status"):
branch pushed to `ajz34`, PR `RESTGroup/rstsr#175` opened in the `pr-writeup`
shape (title `feat: add matrix_norm, vector_norm, matrix_rank and
matrix_power on the BLAS devices`; Changes = New features ×2 + Documentation
×3; Details = empty-norm design, `power_of` view, faer files doc-only,
pre-existing `cargo doc --deny warnings`, follow-ups, one test line).

First head `234c183`: 11/12 checks green, **clippy red** — `E0282` at
`assert_eq!(rt::linalg::vector_norm((v.view(), (2, AxesIndex::Val(0)))).shape(), &[])`
in `func_f64/norm.rs`, on **all five** device crates. CI clippy runs
`cargo clippy --all-targets --all-features -- -D warnings`, which compiles
every test target under the workspace-wide full feature set; the per-device
default-feature `cargo test` builds accept the bare `&[]` (and the isolated
snippet compiles), and no single device feature (`ilp64`, `faer`, `lapacke`,
`sci`) reproduces it — the trigger is the combined set (not isolated).
Fix `db10133`: both empty-shape asserts spell `&[] as &[usize]` (the core
tests' idiom); the exact CI command clean locally, norm tests 17/17 on
OpenBLAS lapack + lapacke. Second head: **12/12 green**, merge state
`CLEAN`, no auto-merge request.

Gate lesson: run `cargo clippy --all-targets --all-features -- -D warnings`
before a push; the ten-config per-crate gate does not compile the test
targets under the full feature set.

Mishap during the bisect: a `git stash`/`pop` pair in the rstsr clone — the
tree was clean (the fix was already committed), so the stash saved nothing and
the pop released the owner's old `261008/rem-edits` stash into the tree with
two conflicts. Recovered with `git reset --hard HEAD`; the stash list verified
identical before/after (the entry is kept on conflict). Rule: never stash in
the owner's rstsr clone.

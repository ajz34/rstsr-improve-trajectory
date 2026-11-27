# DECISIONS — `matrix_norm` / `vector_norm` / `matrix_rank` / `matrix_power` on the BLAS devices

Recorded 2026-11-27 (Asia/Shanghai). rstsr `2a19a51` (`main`: cho_factor /
cho_solve #174), rstsr-ffi untouched, clean trees. **No grill was run**: the
survey found every numerical dependency already on the BLAS devices, so the
feature was judged low-risk and three design questions were asked inline.
Their answers arrived on screen and are transcribed below (agent-authored).
The owner's closing instruction: "Good. You are going to document it in a new
directory in rstsr-improve-trajectory. Not start now." — **nothing is
implemented**; `PLAN.md` is the hand-off for when the go is given.

## Owner's answers (agent transcription; given on screen 2026-11-27)

- **Singular base with `n < 0`** — "Keep the BLAS error (Recommended)":
  BLAS `inv` errors (`GETRF` `info > 0` → `InvalidValue`), faer returns NaN,
  NumPy raises `LinAlgError`; document the divergence and assert `is_err()`.
- **Code layout** — "Port into blas_impl/ (Recommended)": follows the
  #168–#174 precedent; two copies of the norm / rank glue to maintain, zero
  risk to faer.
- **PR split** — "One PR for all four".

## Scope

- **D1** Four entries on the five BLAS devices, through the shared trees:
  new files `rstsr-linalg-traits/src/blas_impl/{norm, matrix_rank,
  matrix_power}.rs` (`norm.rs` holds `matrix_norm` and `vector_norm`),
  symlinked into `crates-device/rstsr-{openblas, mkl, blis, aocl, kml}/src/
  linalg_auto_impl/` with a `pub mod` line in each real `mod.rs`. Tests in
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_{f64, c64}/`, the
  same symlinking. No `faer_impl` change, no `rstsr-blas-traits` source edit,
  no FFI, no driver routine, no `rstsr` facade code edit (`rt::linalg` globs
  the prelude). Local verification as the siblings: OpenBLAS (OpenMP) under
  `lapack` and `lapacke` (full new subset), MKL and AOCL (new subset), BLIS
  and KML `cargo check --all-targets`.
- **D2** Port, do not refactor. The faer bodies are copied into `blas_impl/`
  and adapted at the seams (the `svdvals` call, the shape helper, the
  bounds). Consolidating the ~85 % device-agnostic glue of `norm.rs` /
  `matrix_rank.rs` into one device-generic helper that faer also calls is
  recorded as a follow-up; it would touch `faer_impl` and need a long explicit
  bound list, for no behavior gain.

## Types and bounds

- **D3** `T: BlasFloat`, real type `TR = T::Real`; `NormReal` is not used
  (it is faer-gated, unexported, and carries faer's `ComplexField` bound).
  Extra `T::Real` bounds only where the body needs them: `Float` +
  `FromPrimitive` for `matrix_rank` (`epsilon`, `from_usize`) and
  `vector_norm` (`from_f64`); `matrix_norm` needs neither. `DeviceBLAS`
  bounds: `LapackDriverAPI<T>` (the four entries hang together under it, even
  `vector_norm` which calls no LAPACK routine), `DeviceCreationAnyAPI<T>` /
  `<T::Real>` / `<usize>`, the `OpAssign*` set of `blas_impl_svdvals_f`, and
  whatever core-op traits the reductions demand (`OpSumBoolAPI<IxD>` for the
  rank mask, the reduce / elementwise families for `T` and `T::Real`) — all
  implemented through `rayon_auto_impl`, so the list is a formality the
  compiler completes. f16 / bf16 are excluded by `LapackDriverAPI<T>`, like
  every sibling entry; c32 / c64 ride `BlasFloat`.
- **D4** Input kinds. `matrix_norm`, `vector_norm`, `matrix_rank`: the three
  read-only kinds (`&TensorAny`, `TensorView`, `Tensor`), body on
  `TensorView` — reductions change shape and dtype, so no consuming overload
  (the faer shape). `matrix_power`: `TensorReference`, the four input kinds
  — read-only kinds return `Tensor<T, DeviceBLAS, D>`, an owned / `TensorMut`
  input is consumed and returned as `Tr` with the power written into it
  (D8). Outputs: `Tensor<TR, DeviceBLAS, IxD>` for the norms (the rank
  depends on `keepdims`), `Tensor<usize, DeviceBLAS, IxD>` for the rank
  (the batch shape of an n-dim input), `Tensor<_, _, D>` / `Tr` for the
  power (the input's static dim). Receivers: bare `Tr` and `(Tr, A)` with
  `A: TryInto<MatrixNormArgs | VectorNormArgs | MatrixRankRtol<TR,
  DeviceBLAS>>`; the power is always `(Tr, isize)`.

## Semantics (faer parity, unchanged)

- **D5** `matrix_norm`: matrix axes = the device-order pair (last two under
  `RowMajor`, first two under `ColMajor`), batch = the rest; `None` →
  `'fro'` (the `l2_norm` reduction on the input directly, no `abs` copy);
  `1` / `-1` abs → sum over rows → max / min; `inf` / `-inf` abs → sum over
  columns → max / min; `2` / `-2` / `'nuc'` the singular values → max / min
  / sum; `keepdims` re-inserts a singleton pair at the matrix-axes position;
  orders a matrix has no norm for → `InvalidValue`, resolved before the
  empty short-circuit; a zero-size dimension anywhere → zeros of the output
  shape, under every order (the documented NumPy divergence). `vector_norm`:
  `None` → `p = 2` (`l2_norm`, no `abs` copy); `1` sum of `|x|`; `0` count of
  nonzeros (`sign(|x|)` summed); general `(Σ|x|^p)^(1/p)` through `pow_f`
  with `TR::from_f64` (non-representable → `InvalidValue`); `inf` / `-inf`
  max / min of `|x|`; `'fro'` / `'nuc'` rejected; axes normalized and
  validated **before** the empty short-circuit (a bad axis errors on an empty
  input too). `matrix_rank`: number of singular values strictly greater than
  `rtol · s_max`; `MatrixRankRtol::{None, Float, Array}` with the default
  `max(M, N) · eps`; an `Array` tolerance is device-checked and broadcast
  against the batch **before** the empty short-circuit; a zero-size matrix
  axis → rank 0 per matrix; an empty batch stays empty; no Hermitian fast
  path (every matrix through the SVD). `matrix_power`: `n = 0` identity; `n <
  0` invert once, then the power of the inverse; shortcuts for `|n| ∈ {1, 2,
  3}`, exponentiation by squaring LSB → MSB above; non-square →
  `InvalidLayout`.
- **D6** Threading: no `with_parallel` (faer-only). `ref_impl_svd_simple_f`
  and `ref_impl_inv_f` apply `with_blas_num_threads` themselves; the stack
  loops stay sequential (the `svdvals` shape); the core reductions and the
  device `matmul` run on the device's rayon pool.
- **D7** Singular base with `n < 0`: keep the BLAS error. `blas_impl_inv_f`
  → `GETRF` `info > 0` on an exact zero pivot → `map_lapack_info` →
  `Err(InvalidValue, "getrf (info = i)")`; faer's `inv` returns inf / NaN;
  NumPy raises `LinAlgError`. The BLAS behavior is the NumPy-like one and is
  inherited from `inv`, not introduced here — it is stated in the module doc
  and the cheat-sheet bullet and locked by a test (`[[1, 2], [2, 4]]` with
  `n = -1` and `-2` → `is_err()`; a *nearly* singular base still returns a
  result, as NumPy does).
- **D8** `matrix_power` in place, the `inv` mechanics: one
  `overwritable_convert_with_order(a, order)` (immutable input → fresh
  buffer; in-order mutable → in place; off-order mutable → `ToBeCloned`
  work buffer). `n = 0`: the identity is written per slice into
  `converted.view_mut()`. `n < 0`: inverted without a copy by
  `blas_impl_inv_f(converted.view_mut().into())?.clone_to_mut()` (the view
  of a `ToBeCloned` is its buffer, so the inversion lands in the buffer; a
  second `clone_to_mut` is a no-op there). `|n| = 1`: returned as is.
  `|n| ≥ 2`: the faer squaring body on `converted.view()` into an owned
  result, then `converted.view_mut().assign_f(result.view())`. The function
  returns the `TensorMutable`; the consuming overloads call `clone_to_mut()`
  (the only write-back), the read-only ones `into_owned()` (no copy for an
  `Owned`). `a.view()` keeps an owned input intact.

## Composition, docs, tests, delivery

- **D9** The SVD-based orders (`2`, `-2`, `'nuc'`, and the rank) go through
  `blas_impl_svdvals_f` — GESDD with `compute_uv = false`, one call per
  matrix slice, input copied once by its `overwritable_convert`. No `?LANGE`
  / `?NRM2` / `?ASUM` / `?IAMAX` translation for the reduction orders (faer
  does not accelerate them either; recorded as a follow-up).
- **D10** Two doc fixes ride along, as their own commit: the "Order notice"
  of `MatrixRankRtol` (`traits_def.rs:1036–1043`) and the module doc of
  `faer_impl/matrix_rank.rs:12–16` say *leading under row-major / trailing
  under column-major*; the code and the tests do the opposite. Reword to
  trailing under row-major, leading under column-major (the `norm.rs` module
  doc wording), no other change. The edit follows `api-doc-conventions`.
- **D11** Delivery: one PR. Branch `261127/blas-norm-rank-power` off `main`
  (rebase first — `main` moved during the survey). Five commits, one per
  batch of `PLAN.md` (B1–B5). PR title in the #172–#174 style: `feat: add
  matrix_norm, vector_norm, matrix_rank and matrix_power on the BLAS
  devices`; the singular-`inv` divergence goes in the Changes part as a
  behavior note, no performance claim anywhere. Fork remote `ajz34`, PR
  against `RESTGroup/rstsr` `main`. **No commit in the rstsr repo until the
  owner says so**; the PR is opened on instruction only.
- **D12** Tests follow the BLAS test size policy: semantics, overloads,
  layouts and errors on n ≤ 6 matrices; fingerprints 2–5 per function and
  dtype, one full-size call each. f64: `matrix_norm` reduction orders
  (`fro`, `1`, `-1`, `inf`, `-inf`) at 1024×1024, SVD orders (`nuc`, `2`,
  `-2`) at a 256×256 leading block (one GESDD each); `vector_norm` (`2`, `1`,
  `inf`, `-inf`, `3`) at 1024×1024 flattened; `matrix_rank` one 1024×512
  call (full rank 512); `matrix_power` `n = 2` (one GEMM) and `n = -1` (must
  reproduce the `inv` fingerprint `143.39005577037764`) at 1024×1024, plus
  the faer 4×4 exponent set. c64 mirrors with complex fixtures. Every
  golden value is generated by a new `# ### matrix_norm` / `# ###
  vector_norm` / `# ### matrix_rank` / `# ### matrix_power` section of
  `func_validation_{f64, c64}.py` (NumPy `np.linalg.norm`, `matrix_rank`,
  `matrix_power`, `inv`), both scripts exiting 0. The faer exact-value tests
  (NumPy's own 2×2 and vector goldens, `test_matrix_rank_numpy`,
  `test_matrix_rank_empty`, the tolerance threshold) are ported unchanged.
  Ported stack tests cover RowMajor and ColMajor devices × both storage
  orders (`stack_tensor`) × a strided view of a larger buffer (the SVD path
  must gather); `matrix_power` adds the in-place overload (same storage,
  off-order write-back) and the D7 singular test.
- **D13** Docs: one "DeviceFaer backend notes" bullet in
  `rstsr/src/docs/cheatsheet_linalg.md` (after the cho bullet): the four
  entries are on the BLAS devices too (GESDD singular values, GETRF + GETRI
  for `n < 0`), `matrix_power` consumes an owned / mutable input in place
  (pass `a.view()` to keep it) and **errors** on a singular base with `n <
  0` where faer returns NaN. No table row (the page's test is faer-backed)
  and no `array_api_standard*` edit (the four are already `Y` with no device
  note). The cheatsheet test is unaffected.
- **D14** Rustdoc: `///` on each `blas_impl_*_f` (the sibling convention),
  title one sentence, the shapes / order / empty rules in named paragraphs
  (the owner's title rule); a short `//!` module doc per file is allowed (the
  eig precedent), and the `matrix_power` one carries the D7 sentence. No
  `D<n>` ids in rstsr code.
- **D15** Out of scope, recorded as follow-ups: BLAS-1 / `?LANGE`
  acceleration of contiguous norms; the faer / BLAS glue consolidation (D2);
  a Hermitian fast path for the rank; f16 / bf16; `check_finite`-style flags
  (ownership is the signal, as everywhere).

## Carried over without a decision number

- Shared-source mechanics: `linalg_auto_impl/<fn>.rs` →
  `../../../../rstsr-linalg-traits/src/blas_impl/<fn>.rs`;
  `tests/linalg_func/func_<dtype>/<fn>.rs` → `../../../../../rstsr-blas-traits/
  src/blas_tests_impl/linalg_func/func_<dtype>/<fn>.rs`; `mod.rs` of the
  `func_*` directories is itself a symlink (one edit reaches all devices),
  `linalg_auto_impl/mod.rs` is a real file per device; rustfmt sorts the new
  `mod` lines.
- Environment: `RSTSR_DEV=1`, `--test-threads=1`, OpenBLAS adds `openmp`;
  `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` for the system OpenBLAS; MKL
  (`MKLROOT`, `MKL_THREADING_LAYER=GNU`) and AOCL (`AOCL_ROOT` +
  `lib_LP64`) per the `blas-lapacke-mkl-test-env` memory;
  `TMPDIR=$HOME/.cache/tmp-cargo` if the `/tmp` quota bites.

# Grill R2 — `schur` (unsorted) on the BLAS devices

State after round 1: rstsr `main` fast-forwarded to `origin/main` `e1edfc8`
(#176 — the bounds refactor merged, squash), branch
**`261128/blas-matrix-functions` created from `main`** @ `e1edfc8`; clean
tree, no rstsr file edited. Recommended answers are marked ➡️; "yes" accepts.

---

## Round 1 answers (agent transcription of the on-screen answers, verbatim)

> Q1: Pull from main, and fork from main.
> Q2: Note row-major and column-major different to `(..., N, N)` and `(N, N, ...)`.
> Note `overwrite_` is rust's lifetime indicator (overwrite=True ->
> TensorMut/Tensor, overwrite=False -> &TensorAny, TensorView).
> Q3: Probably we need a `sdim: Option<usize>` field, and we only have None
> since we do not apply sort, but leave it for future. Also, implement some
> From trait for `SchurResult -> (T, Z)`.
> Q6: I think we still need usual fingerprints at 1024 size, not only
> self-validation. Follow other lapack function fingerprint values, should be
> 1-4 values.
> Q8: Note no PR, should implement to matrix function implemented, but we now
> only focus on schur. Anyway, this is going to controlled by myself.
> For other questions, follow your recommendation.

### What that settles

- **Q1 done**: `main` @ `e1edfc8`; `261128/blas-matrix-functions` forked
  from it (not pushed). The bounds refactor is in `main`, so the new builder
  and entry use the short bounds (`B: BlasDriverBaseAPI<T> + GEESDriverAPI<T>`,
  `DeviceBLAS: LapackDriverAPI<T>`) from the start — the stacking cost of
  R1/Q1 is gone. The local branch `261128/blas-base-trait-bounds` @
  `2428d3f` is merged upstream (squash) and can be deleted at your leisure.
- **Q2 accepted, with two notes to record** (decision text and the module
  doc): (a) matrix slices are `(..., N, N)` under a row-major device and
  `(N, N, ...)` under a column-major one — the `StackLayout` rule; (b) SciPy's
  `overwrite_a` is expressed by ownership: `overwrite_a = True` ↔ `Tensor` /
  `TensorMut` (consumed as scratch), `overwrite_a = False` ↔ `&TensorAny` /
  `TensorView` (read-only, factored from a copy).
- **Q4, Q5 (with the `vectors` knob), Q7, Q9 (gap notices in `DECISIONS.md`,
  skill untouched), Q10**: accepted as recommended.
- **Q8**: no PR now; the campaign branch runs until the matrix functions are
  implemented, `schur` first; commits and PRs are the owner's call at each
  step (no auto-commit, no push, no PR without the word).

### What round 1 opened (this round)

- Q3's `sdim` field: the typing of the third field (Q11).
- Q6's "usual fingerprints at 1024, 1–4 values": which quantities — the
  factors themselves are not build-portable (R1 §4), so the choice is between
  build-portable values derived from `T` and OpenBLAS-only values of `T`,
  `Z` (Q12).

---

❓ **Q11 - `SchurResult` with the `sdim` slot**: three generic parameters,
`S` instantiated as `Option<usize>` now — the `LuResult<P, L, U>` /
`EigResult<W, VL, VR>` rule.

- `pub struct SchurResult<T, Z, S> { pub t: T, pub z: Z, pub sdim: S }` in
  `traits_def.rs` (`#region schur`); rustdoc: "Schur decomposition result:
  the Schur form `T` and the Schur vectors `Z` (`A = Z T Zᴴ`); `sdim` is
  `None` unless eigenvalues are sorted."
- Every current form: `SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T,
  DeviceBLAS, D>, Option<usize>>`, `sdim = None` (no `sort`).
- Conversions: `From<(T, Z)> for SchurResult<T, Z, Option<usize>>` (sets
  `sdim = None`) and `From<SchurResult<T, Z, S>> for (T, Z)` for any `S`
  (drops `sdim`) — your `SchurResult -> (T, Z)`; plus the generic
  `From<(T, Z, S)>` / `Into<(T, Z, S)>` pair, the house rule.
- Why generic: a later sorted form on a stack returns a **batch-shaped**
  `sdim` (SciPy: per slice), which is a tensor, not an `Option<usize>`; the
  generic slot takes it without touching the struct or the existing forms.
  `Option<usize>` stays the instantiation of every form that exists today.

Alternative: a concrete `sdim: Option<usize>` field (two generics), changed
to a generic slot when the sorted form arrives.

➡️ Yes, the generic slot.

---

❓ **Q12 - The 1024 fingerprints: build-portable values derived from `T`,
1–4 per dtype**: the usual `test_schur` (f64, c64) with SciPy-referenced
values from the validator, as every LAPACK-backed entry — the values are the
spectrum, which is the only quantity of the factors that agrees across
OpenBLAS, MKL and AOCL (`<= 8e-12` measured), so the test runs in every
library's subset, as the other entries' do.

- **f64**, manifest `a-f64` at 1024: `fp(sort(re w))`, `fp(sort(|im w|))`
  — 2 values, `w` read from `T` in the test (1x1 blocks and the standardized
  2x2 blocks: `a ± b i` with `b = sqrt(-t · t')`); plus the SciPy docstring
  3x3 example `fp(T) = 5.344552916503`, `fp(Z) = -0.119518079348` (portable
  to `2e-16`, the only fingerprint of the factors themselves). 4 values.
- **c64**, manifest `a-c64` at 1024: `fp(sort(|w|))`, `fp(sort(re w))`,
  `fp(sort(im w))` (`w` = diagonal of `T`; the c64 modulus convention where
  applicable) — 3 values. No `T` / `Z` fingerprint (complex factors differ
  at `n = 3` already).
- Validator sections `# ### schur` in `func_validation_{f64,c64}.py` compute
  exactly these from SciPy (`T, Z = schur(a)`, `w = eigvals(T)`), printed
  at full precision as today.
- The driver-level 1024 case (`driver_impl/f64/gees.rs`,
  `driver_validation_f64.py`) takes the same spectrum values for `dgees`
  and `zgees` (from the builder's `w` directly).
- Relations (`A = Z T Zᴴ`, `Zᴴ Z = I`, structure) stay in
  `test_schur_relations`, as with the other entries.

Alternative: `fp(T)` / `fp(Z)` of the 1024 cases as well, pinned to system
OpenBLAS only (they differ by O(1) on MKL / AOCL / other OpenBLAS builds;
those libraries' subsets would skip `test_schur`, and CI's runner CPU may
select other OpenBLAS kernels than this machine).

➡️ Yes, the build-portable set.

---

## Not questions (recorded as consequences)

- The per-slice loop, write-back rules, error mapping, the `vectors` knob,
  the gap notices (four rows for the skill), the docs set and the recording
  layout are as recommended in R1 and go into `DECISIONS.md` unchanged.
- After your R2 answers: `DECISIONS.md` (D1–Dn) and `PLAN.md` (batches,
  files, test names, validator sections) in this subfolder; the task-dir
  README and a memory note updated; no rstsr edit until your word.

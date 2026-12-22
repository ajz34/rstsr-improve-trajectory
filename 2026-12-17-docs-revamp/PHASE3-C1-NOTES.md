# PHASE3-C1-NOTES: core group C1 (manipulation, asarray, creation, astype, linalg, ext_linalg)

Writer: MiniMax-M4 (`phase3-c1-writer`). Base `0d6024fa` on `261217/docs-revamp`,
existing checkout `/home/a/rstsr_pack/rstsr`. No commit, push, rebase, fetch, or
worktree. No runtime, signature, export, Cargo, CI, book, facade, or
linalg-traits change.

## 1. Scope completed

All C1 modules were reworked in one pass:

- `tensor/manipulation/`: `transpose` (+ `reverse_axes`, `swapaxes`),
  `expand_dims`, `flip`, `squeeze`, `moveaxis`, `into_dim`, `to_contig`
  (+ `to_prefer`), `to_layout`, `repeat`, `roll`, `tile`, `reshape` family,
  `broadcast` (`broadcast_shapes`, `broadcast_arrays`, `to_broadcast`),
  `into_compatible_shape` (+ deprecated `assume_contig` family), `flip_trans`.
- `tensor/asarray.rs`, `tensor/creation.rs`, `tensor/creation_from_tensor.rs`,
  `tensor/astype.rs`.
- `tensor/linalg/`: `vecdot`, `matrix_transpose`, `matmul` (+ `matmul_from`,
  `matmul_with_output`), `outer`, `trace`, `cross`, `tensordot`.
- `tensor/ext_linalg/`: `ext_matmul`, `ext_vecdot`, `ext_tensordot`,
  `ext_outer`, `ext_cross`.
- Module headers: `manipulation/mod.rs` (+ `exports`), touched manipulation
  submodules, `linalg/mod.rs`, `ext_linalg/mod.rs`.
- `doc_draft` tests for every changed visible example; new
  `tests/doc_draft/creation/test_asarray.rs`.
- `tests/tracking/doc_coverage.csv`: 30 rows moved to batch `P3-C1` with
  `adaptive; overload=O?` notes; 4 new rows (`tensor/linalg/tensordot.rs`,
  `tensor/manipulation/flip_trans.rs`, `tensor/manipulation/mod.rs`,
  `tensor/ext_linalg/mod.rs`).

## 2. Nested agents (all `deepseek-account/deepseek-flash` at reasoning effort `high`)

| Agent | Role | Report |
| --- | --- | --- |
| `c1-scout-a` | manipulation simple anchors, `flip_trans` | `PHASE3-C1-SCOUT-A.md` |
| `c1-scout-b` | repeat / roll / tile / reshape / broadcast / into_compatible_shape | `PHASE3-C1-SCOUT-B.md` |
| `c1-scout-c` | asarray / astype / creation / creation_from_tensor | `PHASE3-C1-SCOUT-C.md` |
| `c1-scout-d` | linalg / ext_linalg | `PHASE3-C1-SCOUT-D.md` |
| `c1-doccode-a` | manipulation `doc_draft` + compile-fail transcripts | `PHASE3-C1-DOCODE-A.md` |
| `c1-doccode-b` | linalg `doc_draft` (per-order examples, dtype assertions) | `PHASE3-C1-DOCODE-B.md` |
| `c1-doccode-c` | new asarray `doc_draft` twin | `PHASE3-C1-DOCODE-C.md` |
| `c1-doccode-d` | review-fix per-mode examples (linalg / ext / concat containers) | `PHASE3-C1-DOCODE-D.md` |
| `c1-doccode-e` | review-fix per-mode examples (reshape family, roll, repeat) | `PHASE3-C1-DOCODE-E.md` |

All prose in `src/` is writer-authored; the doc-code workers only touched
`tests/doc_draft/**`.

## 3. Gates (run from `/home/a/rstsr_pack/rstsr`, after the final edit)

- `cargo test -p rstsr-core --test entry_row_cpu --features "backtrace row_major" --no-default-features -- doc_ --test-threads=1`:
  193 passed, 0 failed (174 before this group).
- `cargo test -p rstsr-core --doc -- --test-threads=1`: 336 passed, 0 failed,
  2 ignored (341 passed before; the difference is removed syntax-only examples).
- `cargo doc -p rstsr-core --no-deps`: clean, no rustdoc warnings.
- `cargo fmt --all -- --check`: clean. `git diff --check`: clean.
- No GPU run.

## 4. Tracker decisions

- `tensor/linalg/tensordot.rs`: new full-tier row (it is `pub mod`, exported in
  the prelude, and had a full docstring, but no CSV row).
- `tensor/manipulation/flip_trans.rs`: `utility` / `minimal` / `done`. Evidence:
  it is `pub` and in `manipulation::exports`, but not in the user prelude
  (`prelude.rs` uses an explicit `rstsr_funcs` list); it is re-exported by
  `rstsr-blas-traits` and reachable as `rt::blas::flip_trans` only under the
  feature `use_blas_traits`; its callers are BLAS wrappers (gemv, gemm, trsm,
  CUDA trsm); ADR-0013 groups it with device-generic helpers. Its docstring was
  corrected (`FlagTrans::CN` error instead of a nonexistent `ConjNoTrans`; copy
  cases; `hermi`), and no `doc_draft` twin was added.

## 5. Uncertainty register (conservative documentation treatment)

- **U1 `to_layout` shape-changing targets are order-dependent.** The copy path
  fills the target in the device default order. Verified: `arange(12)
  .into_shape([3,4]).to_layout([2,6].c())` prints `[[ 0 1 2 3 4 5]\n [ 6 7 8 9
  10 11]]` under `RowMajor` and `[[ 0 2 4 6 8 10]\n [ 1 3 5 7 9 11]]` under
  `ColMajor`. Documented with the (b) notice and per-order examples; the
  previous order one-liner was false. Whether this is intended (it matches
  default-order `reshape`) is not decided here.
- **U2 `to_prefer` tests `c_prefer` / `f_prefer`, not contiguity.** A layout
  with gaps can still be preferred, so the result may be a non-contiguous view.
  Documented exactly, with a tested example. `numpy_differences_resolved.md`
  has an ambiguous sentence about this; it was not edited (outside C1 file
  scope).
- **U3 `expand_dims(None)` panics**, at `AxesIndex::as_ref`, in the fallible
  `expand_dims_f` as well. Documented as a panic in both forms. The Panics
  bound was corrected to result-axis positions (`0..=N+k-1`).
- **U4 `moveaxis(None, ..)`** is an error (`InvalidValue`), unlike `()` which is
  an identity view. Documented.
- **U5 `repeat` rejects every list-form axis**, including a length-1 list and
  `()`. The old docs claimed `()` was the flattened form. Documented in
  `# Call forms` and `# Panics`.
- **U6 `roll` broadcast rule.** A shift list longer than one element paired
  with a one-element axis list is rejected; NumPy sums it onto that axis. The
  source comment claims accumulation. Documented as a difference.
- **U7 `tile`.** A single integer repeats the last existing axis (the old
  "new last axis" claim was wrong). A negative count in a tuple panics during
  argument conversion, also in `tile_f`. Documented.
- **U8 reshape-family shape rules.** Only `-1` is special; other negatives are
  errors. Documented in all four anchors. `[0, -1]` is a static divide-by-zero
  reading and is not documented as a contract.
- **U9 RESOLVED.** The `vecdot` / `ext_vecdot` order difference is now a registry
  entry in `rstsr-core/tests/tracking/numpy_differences.md`
  ("`vecdot` free axes align by the device default order"), and the `vecdot`
  accordance section states the NumPy contrast (last-axis alignment and the
  `axes` spelling). Both pages carry per-order examples.
- **U10 non-`ext_` linalg dtype rule.** Mixed primitive dtypes do not compile.
  Same-width real/complex products may compile through `num_complex`; this was
  not verified, and the docs make no claim about it.
- **U11 `tensordot` efficiency notice.** A GEMM-backed fast path for
  reshapeable contractions exists in the CPU serial source and its test; other
  devices were not audited, so the docs name the CPU serial device.
- **U12 `matmul_from` `beta = 0` non-read.** Checked in CPU serial, faer, and
  CUDA sources; HIP and other backends were not audited, and the docs name the
  three.
- **U13 `astype`.** Complex-to-bool is implemented (the Array API requires it);
  complex-to-real is not; `usize`/`isize` and 128-bit cross-casts are absent.
  Numeric casts truncate toward zero then saturate, `NaN` becomes zero. Source
  reading plus core tests; no new device run.
- **U14 `asarray`.** Raw inputs return `IxD`, tensor inputs keep `D`; the
  scalar forms cover a closed list of 16 types; tensor forms without `order`
  use `TensorIterOrder::default()`, not the device default order. The prose was
  corrected accordingly.
- **U15 RESOLVED by policy §4(c)** (commit `00492a46`). The canonical sentence
  "Logical values are identical under [`RowMajor`] and [`ColMajor`]; the memory
  layout of a newly allocated result follows the device default order." is now
  the last prose line on `tril`, `triu`, `diag`, `meshgrid`, `concat`, `hstack`,
  `vstack`, `stack`, `tile`, `outer`, `ext_outer`, `tensordot`, and
  `ext_tensordot`; Returns owns the concrete layout contract on each of them.
  No per-order value example was added for allocation alone.
- **U16 `broadcast_shapes`** takes an explicit `order` and consults no device;
  its device-order warning div was replaced by an explicit-order statement.
- **U17 Compile-fail transcripts** were recaptured from a scratch crate
  (`rustc 1.102.0-nightly`) for `reshape` and `to_broadcast`. The
  `to_broadcast` transcript path was normalized to a repo-relative path, and
  its source line numbers were kept in step with later edits and formatting.
- **U18 `trace_with_dtype`** stays minimal-tier; a `doc_draft` twin was added.
  `assume_init` and `into_atleast_*` stay minimal without order notices.

## 5b. Review-fix pass (after `00492a46`)

Reviewed by `phase3-c1-glm` (semantic) and the Kimi readability review. Every
finding was fixed in this pass:

- **Semantic M1** `reshape` anchor: the stale "negative values count from the
  back" line was replaced by the `-1`-only rule, and the Returns bullets now say
  "layout-not-compatible" and "copy-on-write".
- **Semantic M2** `asarray` Panics: a longer input is accepted (the required
  extent is checked against the storage length), so the bullet now states the
  exact shorter / longer behavior instead of an equality claim.
- **Semantic M3** registry entry added to `numpy_differences.md`; `vecdot`
  accordance gained the NumPy free-axis and `axes`-spelling contrast.
- **Semantic M4** `concat` Parameters again lists every accepted container,
  including `&Vec<&TensorAny>` and `&Vec<TensorAny>`; the two forms are now
  covered by a doc_draft test.
- **Kimi M2** `ext_vecdot` and `ext_tensordot` carry their own parameter-local
  `Overloads:` inventories; no example gallery was restored; tracker notes say
  the forms are local.
- **Kimi M3** per-mode examples added to all nine pages: `ext_vecdot`,
  `ext_cross`, `reshape_with_args` (including the `copy = true` order case),
  `change_shape`, `into_shape`, `into_compatible_shape`, `matmul_from`,
  `matmul_with_output`, `uninit`.
- **Kimi M4** `asarray` gained a `Notes of API accordance` section and the
  verbatim (b) warning template.
- **Lows and nits**: `triu` borrowed-input layout qualifier in Returns; eleven
  `to_prefer` variant titles; visible `to_compatible_shape_f` calls; verbatim
  warning on `asarray` and `cross`; NumPy `ndmin=1` and `vecdot` `axes`
  differences in accordance; `astype` 128-bit and NaN/inf wording; `arange`
  `start + i * step`; `matmul` axis-reversed shape wording; merged-snippet
  blank lines, duplicated basic calls, repeated lead-ins, and prefix-free
  `println!`; `roll` / `repeat` RowMajor doc_draft assertions; tracker header
  replaced by the adaptive one-presentation rule; the misplaced `uninit`
  ColMajor block moved to the `uninit` page; module `//!` headers added to
  `matrix_transpose`, `outer`, `tensordot`, `trace`, `vecdot`; the O3 tables of
  `hstack`, `vstack`, `atleast_1d`, `atleast_2d`, `atleast_3d` removed with
  their forms preserved in Parameters / Returns; `ext_cross` shared-axis
  accordance; `matmul_from` inline Netlib GEMM / GEMV link; `tensordot`
  efficiency notice scoped to the CPU serial device; `to_layout` wording
  "axes of size other than 0 or 1"; trailing whitespace.
- The untracked `tests/doc_draft/creation/test_asarray.rs` remains present and
  wired through `creation/mod.rs`; it must be `git add`ed before commit.

Gates after this pass: doc_draft 204 passed / 0 failed; doctests 349 passed /
0 failed / 2 ignored; `cargo doc` clean; `cargo fmt --check` and
`git diff --check` clean.

## 6. Out-of-scope runtime issues (not changed by Phase 3)

- **R1** `expand_dims_f(None)` panics instead of returning `Err`.
- **R2** `roll`: one-element axis list with a multi-element shift list differs
  from NumPy; the source comment claims accumulation.
- **R3** reshape with a zero entry and `-1` may divide by zero
  (`reshape_substitute_negatives`), static reading.
- **R4** `tile` and `repeat` compute output sizes with unchecked products.
- **R5** `to_layout` shape-changing copy depends on the device default order
  (see U1); a dedicated ColMajor `doc_draft` case now exists.
- **R6** `vecdot` with 0-d operands and an explicit empty axis pair may be
  accepted although the docs say "scalar not allowed"; unresolved, not
  documented.
- **R7 DISPOSITION.** `concat` with `&Vec<TensorAny>` and `&Vec<&TensorAny>` is
  now covered by `doc_concat::test_doc_container_forms` (all four spellings
  asserted). The bare `Vec<TensorAny>` and bare `Vec<&TensorAny>` containers of
  `concat` still have no doc_draft case; they are accepted by the same impl list
  and are documented.
- **R8** `flip_trans` returns `Ok` unchanged for a `CN` view already in order;
  the docstring now says so.

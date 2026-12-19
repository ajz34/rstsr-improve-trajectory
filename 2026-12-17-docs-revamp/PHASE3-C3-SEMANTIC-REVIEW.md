# Phase 3 C3 independent semantic review

Reviewer: `phase3-c3-glm` (GLM-5.4, independent semantic review). Read-only on
`/home/a/rstsr_pack/rstsr`: no edit, commit, fetch, GPU run, or nested writer.

Scope reviewed: the complete uncommitted C3 diff on `261217/docs-revamp` at base
`1f5c49fc` (48 files, +1843/-1188): `rstsr-core/src/tensor/{reduction,sorting,
searching,set,nonzero,diff,map_elementwise}.rs`, `tensor/operators/{op_clip,op_where,
op_tri}.rs`, `operators/sorting.rs`, the core `doc_draft` twins,
`tests/tracking/{doc_coverage.csv,numpy_differences.md}`, the linalg `doc_draft`
clippy cleanup, and the comment-only changes in `blas_impl/{det,qr}.rs` and two
`rstsr-blas-traits` test files. Policy read in full: skill `api-doc-conventions`
(SKILL.md sections 1-10), `overload-patterns.md`, `PHASE3-API-REVAMP.md`,
`PHASE3-DECISIONS.md`, `PHASE3-C3-SCOUT-BRIEF.md`, `PHASE3-C3-NOTES.md`, and
scout reports A-F. References: pinned NumPy 2.5.2 (`48fecee545`), Array API
2024.12 / 2025.12 stubs, rstsr source and device crates.

## 1. Verdict

| Severity | Count | Blocking? |
| --- | --- | --- |
| Critical | 0 | - |
| Major | 2 | yes |
| Medium | 3 | should be fixed before commit (all doc-only or tracker-only, minutes) |
| Low | 5 | optional / follow-up |

**Not ready to commit as the C3 group commit.** The authored prose is, with the
exceptions listed below, source-accurate and well evidenced; the two Major items
are (M1) a C3-introduced test that fails under the feature set CI uses, and
(M2) a tracker status (`full,done`) for two modules whose public anchors are
entirely undocumented, justified by a policy exemption that the policy does not
grant. "All done" must not be accepted for core until M2 is resolved either by
documenting the generated anchors or by narrowing the two rows.

## 2. Gates run by this review

| Gate | Command | Result |
| --- | --- | --- |
| Core doctests | `cargo test -p rstsr-core --doc` (default features) | 349 passed, 0 failed, 2 ignored |
| Core doc_draft, serial entry | `--no-default-features --features "backtrace row_major" --test entry_row_cpu -- doc_draft` | 218 passed, 0 failed |
| Core doc_draft, faer entry, `backtrace` on | `--features backtrace --test entry_row_faer -- doc_draft` | 218 passed, 0 failed |
| Core doc_draft, faer entry, **CI feature set** | `--test entry_row_faer -- doc_draft` (default features) | **217 passed, 1 failed** (M1) |
| Core rustdoc | `RUSTDOCFLAGS="-D warnings" cargo doc -p rstsr-core --no-deps` (forced rebuild) | clean |
| Linalg clippy | `cargo clippy -p rstsr-linalg-traits --all-targets --features faer -- -D warnings` | clean |
| Linalg doc_draft | `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --features faer --test doc_draft -- --test-threads=1` | 402 passed, 0 failed |
| Linalg doctests | `RSTSR_DEV=1 cargo test -p rstsr-linalg-traits --features faer --doc` | 108 passed, 0 failed |
| Format / whitespace | `cargo fmt --all -- --check`; `git diff --check` | clean |
| Runtime-free check | comment-stripped text of all 15 touched `src/` and blas-test files compared with `HEAD` | identical; only whole-line comment lines differ |

Environment notes, not C3 defects: without `RSTSR_DEV=1` the linalg tests fail
to link in this checkout (`undefined symbol: cblas_*`), and `entry_row_cpu` does
not compile under default features because of a C1-era file
(`tests/doc_draft/creation/test_asarray.rs:98`, byte-identical to `HEAD`).
CI's `tier1-core / integration-tests` job runs that binary with default
features; the lead may want to look at that separately.

## 3. Major findings

### M1. New twin `doc_clip::test_doc_orders` fails under the CI feature set

- Evidence: `rstsr-core/tests/doc_draft/operators/test_operators.rs:375`
  asserts `panic_msg.starts_with("RSTSR Error: InvalidLayout")`. With default
  features `backtrace` is off, so `rstsr_unwrap` panics with
  `RSTSR Error (backtrace disabled): InvalidLayout(...)`
  (`rstsr-common/src/error.rs:122`). Reproduced: `entry_row_faer` default
  features gives `test doc_draft::operators::test_operators::doc_clip::test_doc_orders ... FAILED`
  at that line; the same binary passes with `--features backtrace`.
- CI impact: `.github/workflows/tier1-core.yml` job `integration-tests-faer`
  runs `cargo test -p rstsr-core --test entry_row_faer --release` with default
  features (`default = ["row_major", "aligned_alloc", "faer", "faer_as_default"]`).
  This job would go red.
- The docstring itself is unaffected: the `clip` doctest only asserts
  `rt::clip_f(&x, (&lo, None)).is_err()`.
- Exact fix (one line): replace the `starts_with` assertion by
  `assert!(panic_msg.contains("InvalidLayout"));` (keep the two `contains`
  checks that follow). The `err_msg` checks above it already use
  feature-independent `contains`.

### M2. Generated `rt::` anchors are undocumented, and the tracker records them as `full,done` through an exemption the policy does not grant

Tracker text: `doc_coverage.csv:57` (`tensor/reduction.rs,reduction,full,done`):
"macro-generated families ... stay documented at module level per the §1.3/§9
exemption"; `doc_coverage.csv:63` (`tensor/operators/,operators,full,done`):
"macro-generated operator surface documented at module level per §9 (unchanged
rationale)". Writer's U1/U2 call this "an interpretation" and defer to the lead.

**Decision requested by the lead: the policy does not exempt these functions.**

- Skill section 1.3 exempts "Macro-generated operator **traits** (`OpAddAPI`,
  `OpSinAPI`, ... ~200 items ...)". Its subject is the trait items; the same
  bullet says their modules point "to the anchors", which presupposes
  documented anchors.
- Section 9 is explicit: "Anchors are the `rt::` free functions and `TensorAny`
  methods (e.g. `rt::sin`, `rt::add`, `%`-as-matmul), documented full-tier like
  any other anchor - including `# Notes of API accordance`". Module `//!` is
  prescribed only for the trait files.
- Section 2 names `sum` and `mean` as examples of full-tier anchors ("the
  panic-version free function of the family ... (`sum`, `mean`, `asarray`)"),
  and section 1.1 assigns `tensor/reduction.rs` and "`tensor/operators/` (the
  `rt::` free functions)" as full-tier modules. Section 1: "When adding a new
  user-facing function anywhere, it is full tier."
- The campaign charter keeps "macro-generated operator traits" minimal/exempt;
  it does not list macro-generated functions.
- Scout A reached the same conclusion (SCOUT-A section 6.1, 8.3) and called
  module-only "a last-resort budget fallback, with an explicit gap note and
  lead approval".

Measured state (`cargo rustc -p rstsr-core --lib -- -W missing_docs`, public
items with no docstring at all):

| Surface | Undocumented public items |
| --- | --- |
| `tensor/reduction.rs` (macros `trait_reduction*`) | 292: 142 free functions (`sum`, `sum_axes`, `mean`, `argmax`, `var_with_dtype`, ...) + 150 `TensorAny` methods |
| `tensor/operators/*` (`trait_unary!`, binary/common macros) | 308: `rt::sin`, `rt::exp`, `rt::add`, `rt::maximum`, ... and their methods |
| whole `rstsr-core` | 990 (291 functions, 415 methods, 108 traits, 90 associated types, 19 associated functions, 57 modules, 5 structs, 4 enums, 1 alias) |

So the two most used pages in rustdoc (`rstsr::prelude::rt::sum`,
`TensorAny::sum`, `rt::sin`, `rt::add`) render without any summary, order
notice, Panics, Device support, or accordance note, while their rows say
`done` (CSV definition: "complies with the policy").

Exact fix, one of:

- (A, policy-compliant) Give the generated anchors per-item docs through the
  macros (a doc argument or `#[doc = include_str!(...)]` per invocation, as
  scout A's Option A describes): full tier for one anchor per family
  (`sum`, `prod`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`,
  `nanargmin`, `nanargmax`, `all`, `any`, `count_nonzero`, `l2_norm`, and the
  operator anchors `add`/`sub`/`mul`/`div`/`rem`/`pow`, comparisons, and the
  `trait_unary!` set), two-line minimal docs for every generated variant and
  method. Editing macro definitions is documentation wiring, not runtime.
- (B, honest deferral) If this exceeds the C3 budget: set rows 57 and 63 to
  `partial`, reword the notes to "generated `rt::` anchors have no per-item
  docs (N items); not exempt under sections 1.3/2/9; scheduled as <batch>",
  and record the decision as a maintainer-visible gap in `PHASE3-DECISIONS.md`.
  The Phase-3 end state ("full public, user-facing rstsr-core surface") is then
  explicitly not reached for core.

Either way the CSV must stop citing a "§1.3/§9 exemption" for free functions.

## 4. Medium findings

### Me1. Module floors: 57 public modules without the mandatory `//!` header; tracker notes partly wrong or missing

Policy section 1.2: "Every public module MUST have a `//!` header". The lint
count is exactly 57 (matches scout F): 9 re-export/prelude modules, 9
operator-trait modules, 4 storage submodules, 35 device/format submodules.

- 12 of the 57 are not mentioned in any row: the 5 `prelude::` inline modules
  (`rt`, `rstsr_funcs`, `rstsr_structs`, `rstsr_traits`, `rstsr_macros`; the
  `prelude.rs` row 83 says `//! added`, `done`), `tensor::exports` and
  `tensor::operators::exports` (row 76, `done`), `storage::exports` (row 86
  names only the 4 storage submodules), `operators::exports`,
  `operators::combined_trait`, `operators::linalg`, `operators::reduction`
  (`operators/mod.rs` has no row at all). The other 45 are mentioned as
  pending: 6 `operators::ops::*` children (row 81) and 4 + 35 submodules
  (rows 86-90).
- Rows 86-89 (`storage/`, `device_cpu_serial/`, `device_faer/`, `feature_rayon/`)
  carry the same copy-pasted note "(4 storage and 35 device/format submodules)
  are still pending" and status `done`, which contradicts "done = complies".
  Correct per-directory counts: `storage/` 5 (4 + `exports`),
  `device_cpu_serial/` 17, `device_faer/` 16, `feature_rayon/` 1.
- Row 80 (`tensor/operators/mod.rs`) says "the submodule floors of
  `src/operators/ops/*` are still pending", but every
  `tensor/operators/op_*.rs` child has a header; those pending children belong
  to row 81.
- The 5 `prelude::` pages are the rustdoc landing pages of the whole `rt::`
  surface.

Exact fix (cheap, doc-only): add one `//!` line to each of the 57 modules
(preferred; low risk), or add per-area rows with `partial`/`todo` and the
correct child lists, and set rows 80, 83, 86-90 accordingly.

### Me2. `diff`: the order sentence is modified and the `n = 0` layout claim overreaches

- `tensor/diff.rs:143-145` extends the section 4 (c) sentence (policy: "MUST be
  this sentence shape") with "... except for `n = 0` without `prepend` or
  `append`, where the result is an owned copy of `x` that keeps its layout."
- `diff_f` calls `TensorIntoOwnedAPI::into_owned`
  (`ownership_conversion.rs:285-292`): the layout is kept only when it covers
  the whole storage; a sliced, offset, or broadcast `x` is gathered into a
  compact K-order copy with different strides. The writer's notes (section 3)
  state the qualifier; the docstring dropped it.
- Exact fix: restore the verbatim (c) sentence and move the exception into
  `# Returns`: "For `n = 0` without `prepend`/`append` the result is an owned
  copy of `x`; it keeps the layout of `x` when that layout covers its storage,
  otherwise it is a compact copy in the iteration order of `x`."

### Me3. `# Device support` is inaccurate on the CPU BLAS device crates

All six CPU BLAS crates alias their device as `DeviceRayonAutoImpl` and compile
the shared `rayon_auto_impl/` tree (22 files incl. `sorting.rs`, `searching.rs`,
`set.rs`, `nonzero.rs`, `op_quaternary_common.rs`, `op_with_func.rs`,
`op_tri.rs`, `reduction.rs`), so they implement every trait in question.

- False statement: `map_elementwise.rs:337-338`, `468-469`, `629-630` say
  `DeviceCpuSerial` and `DeviceFaer` "are the only devices implementing the
  closure-carrying elementwise operator".
- Omitted (list is "serial, faer, CUDA/HIP", BLAS crates missing):
  `sorting.rs:88` (argsort), `:269` (sort), `:456` (sort_custom), `:581`
  (argsort_custom), `searching.rs:104`, `nonzero.rs:84`, `op_clip.rs:454`,
  `op_where.rs:260`. By contrast `op_tri.rs:210/627` and
  `reduction.rs:1384/1659/1808/2465` do list them, so the module is also
  internally inconsistent.
- Stale list left behind: `set.rs:362` (`unique_values` accordance note) still
  says "`DeviceFaer`/`DeviceOpenBLAS` currently return first-occurrence order
  for half/bf16", contradicting the same page's "DeviceFaer and the six CPU BLAS
  device crates"; the same stale pair is in `operators/set.rs:48` and
  `numpy_differences.md:462-463`. The CSV row 61 claims the device list was
  corrected.
- Exact fix: for each listed line insert "and by the CPU BLAS device crates
  (which share the rayon-backed implementation)"; for the three `map` pages
  replace "which are the only devices implementing ..." with "the CPU BLAS
  device crates share the rayon-backed implementation"; in `set.rs:362`,
  `operators/set.rs:48`, `numpy_differences.md:462-463` write "every other CPU
  device (`DeviceFaer` and the CPU BLAS device crates)".

## 5. Low findings

- L1 Twin-first gaps (policy 5.1: every displayed output asserted in a
  `doc_draft` run). `reduction.rs:1154-1155` displays
  `[[ 1.707825127659933]]` for `rt::std_with_args(&a, true)`, but
  `doc_std_with_args::test_doc` (`test_reduction.rs:344-365`) never calls that
  form; add the call and the string assertion.
  `doc_reduce_all::test_doc_orders` (`test_reduce_custom.rs:26-45`) prints the
  RowMajor result but never asserts it; add
  `assert_eq!(format!("{r}"), "123456");`. (Both values are right: the doctests
  assert them.)
- L2 `var_with_args`/`std_with_args` call forms (`reduction.rs:991`, and the
  pointer on the std page) list integer lists as "isize, i32, i64, usize";
  `impl_reduce_args_from_int_container!` also accepts `Vec<u32>`, `Vec<u64>`,
  and arrays of them. Either list them or write "and their unsigned variants".
- L3 `unique_values` page structure: the order paragraph is stated twice
  (`set.rs:263` before the div and `:276` after it), the f16/bf16 fallback
  appears in the bullets and again in `# Device support`, and "Inputs may have
  any rank ...; an empty input returns a length-0 output" sits under
  `# Device support` although it is an input/return contract. Keep one
  statement of each (policy section 3: remove repeated statements).
- L4 `allclose` `# Call forms`: the tuple forms `(rtol,)`, `(rtol, atol)`,
  `(rtol, atol, equal_nan)` exist only for `f64` (`rstsr-dtype-traits/src/
  isclose.rs:115-150`); add "(f64)" or "for other tolerance types use an
  [`IsCloseArgs`] value".
- L5 `std_with_args` prose "(`M / (M - correction)`, then `sqrt`)" reads as if
  the factor alone is square-rooted; the kernel multiplies the population std
  by `sqrt(M / (M - correction))` (`auto_impl/reduction.rs:282-300`). Suggest
  "`std = sqrt(M / (M - correction) * population variance)`".

## 6. Explicit coverage: what was verified correct

Reductions (`reduction.rs`)

- Custom reduce closure contract: `reduce_all`/`reduce_axes`/`reduce_with_args`
  state K (storage) visit order, possible chunking/reassociation, `f_init`
  callable any number of times (9 accumulators in `unrolled_reduce`, rayon
  fold/reduce splits), `f_sum` associative with `f_init()` as identity (it is
  applied to identity-valued accumulators), `f_out` once per output cell,
  `Send + Sync`, empty input `f_out(f_init())`. All confirmed in
  `rstsr-native-impl/src/cpu_{serial,rayon}/reduction.rs`. The per-mode example
  (`123456` / `142536`) follows from the sequential path taken below the 1024
  and 32 switches, and both twins run on serial and faer entries.
- `dim_split_axes` rejects duplicate and out-of-range axes; an empty axes list
  reduces nothing (`axis_index.rs:390-423`, `indexer.rs:465-489`).
- `OpReduceCustomAPI` exists only for `DeviceCpuSerial` and the rayon auto-impl
  (hence faer and CPU BLAS crates); absent on CUDA/HIP (0 mentions).
- `var`/`std`: `TOut = T::Real`, `T: ComplexFloat` (integers/bool do not
  compile), factor `M / (M - c)` (`sqrt` of it for std) computed in `f64`, NaN
  when `M - c <= 0` (`operators/reduction.rs:71-84`); output layout in K order.
  NumPy 2.5.2 signatures of `var`/`std` quoted correctly.
- `VarArgs`/`CumulativeArgs`/`IsCloseArgs` call forms verified against the
  `From`/`TryFrom` impls (only L2/L4 nits). Cumulative output layout
  `layout_for_array_copy(.., K)`; 0-D and n-D `axis = None` rejected;
  `OpCumSum/ProdAPI` on CPU serial, rayon auto-impl, and CUDA/HIP.
- `allclose`: promoted-type comparison, NaN pair close only under
  `equal_nan`, infinities unguarded (`isclose.rs:99-112`), zero extent refused
  on serial, rayon, and CUDA; operands broadcast by device default order; the
  RowMajor `true` / ColMajor `false` example is twin-asserted. `isclose` is a
  free function of `rstsr-dtype-traits` and not in the prelude.
- Module header: whole-array forms iterate in K order (rayon path translates
  with `TensorIterOrder::K`); raveled arg forms report a RowMajor flat index
  (`reduce_all_arg_cmp_cpu_rayon(.., RowMajor, ..)`).

Sorting / searching / set / nonzero / diff

- `SortArgs` forms (`()`, `None`, `isize`, `bool`, pairs, triple, struct) match
  `operators/sorting.rs`. NaN last in both directions is the `OpSortAPI`
  contract; `sort_custom` reverses the comparator (`sorting.rs:425`), so NaN
  comes first there. Complex declined by the wrapper; 0-D panics through
  `rstsr_check_axis!`. `ExtSortCmp` covers bool, integers through 128 bits,
  f32/f64, f16/bf16, complex; `CudaSortCmp` adds f16/bf16 but no 128-bit.
  Examples `argsort` `[2 0 1]` / `[0 2 1]` and `sort` `[1 3 NaN]` / `[3 1 NaN]`
  recomputed by hand.
- NumPy 2.5.2: `sort`/`argsort` have `*, stable=None, descending=None`;
  `descending` "Values that are NaN are sorted to the end for both orders",
  `versionadded:: 2.5.0`. `PyArray_Clip` raises for two NULL bounds while
  `_clip` returns `um.positive(a)` (first in v2.1.0). `diff` returns `a` for
  `n == 0` before axis checks, raises for `n < 0` and `axis=None`, expands
  scalar sides. `unique`: `return_index` = first occurrences, inverse reshaped
  to the input shape, `equal_nan=True`, `sorted=True`.
- `searchsorted`: forms (`()`, `None`, `SearchSide`, `&str`/`String`/`&String`,
  `Vec<T: Into<usize>>`, `&Vec`, `(side, sorter)`, struct), no bare `bool`
  args, same element type for both operands, `f16`/`bf16` unconditional in
  rstsr-core.
- `unique_*`: first-occurrence order for complex and for the non-ascending CPU
  fallbacks; the rayon fast-path list omits the `half` arms
  (`auto_impl/set.rs:14-38`), so f16/bf16 are first-occurrence on every
  non-serial CPU device. Inverse/counts examples for both orders recomputed.
  Array API 2025.12 `isin(x1: array | int, x2: array | int, /, *, invert=False)`.
- `nonzero`: empty input returns one empty tensor per dimension; CPU bound
  `ExtZero + PartialEq`; CUDA bound `CudaDType + CudaEqCmp`.
- `diff`: result length `max(0, len - n)`, early stop on an empty axis, sides
  validated for device, rank, and off-axis shape, `Sub` bound excludes `bool`,
  `AxisIndex` integer types listed correctly; the 2-D example was already in
  `doc_diff`.

Operators and maps

- `clip`: `ClipScalar` set (bool, i8..i64, u8..u64, f32, f64), `Some(v)` not
  promoted, `min(max(x, lo), hi)` so `lo > hi` gives `hi`, NaN propagates,
  `ClipRes: ExtReal`, per-mode example twin-asserted.
- `where`: no scalar/scalar impl; scalar bound `num::Num` excludes `bool`;
  layout from `layout_for_select_output`.
- `pack_tri`/`unpack_tri`: `dim_split_at` covers the ndim check; pack bound
  `Clone` (CPU) / `CudaDType`, unpack bound `ComplexFloat`; the 1-D ColMajor
  example `[[1 4 5] [4 7 8] [5 8 9]]` is twin-asserted.
- `map` family: output layout from `layout_for_array_copy(..,
  TensorIterOrder::default())`; `mapi` panics on a broadcast layout; `mapb`
  per-mode example twin-asserted; `_fnmut` forms need the serial impl because
  the rayon impl requires `Send + Sync`.

Linalg and blas comment changes

- Linalg `doc_draft`: every hunk is a recognized clippy fix
  (`needless_range_loop`, `single_element_loop`, `err_expect`, `needless_borrow`,
  type-alias extraction, `approx_constant`). The one literal change
  `0.6931471805599453` -> `std::f64::consts::LN_2` is bit-identical
  (`0x1.62e42fefa39efp-1`). No test name, `#[cfg]` gate, expected string, or
  comparison direction changed.
- `blas_impl/det.rs`: owned input reaches `blas_impl_det_f` as `view_mut()`, so
  an in-order owned tensor is destroyed; an off-order mutable one is
  `ToBeCloned` and is not written back because `TensorMutable` has no `Drop`
  impl and `det` never calls `clone_to_mut`. Comment accurate.
- `blas_impl/qr.rs`: owned input is passed as `view()`, so only an in-order
  mutable input is destroyed. Comment accurate and correctly different from
  `det`.
- `cho_solve.rs` test comment: `DeviceBLAS::same_device` compares thread count
  and default order (`device_impl/device.rs:40-44`) and `solve_stack_f`
  asserts it (`stack.rs:327`). `solve_symmetric.rs` comment: `a` reaches the
  `SYSV` builder as `a.view()`. Both accurate.

Registry (`numpy_differences.md`)

- Eight corrected or added entries checked against the references above; cited
  test names `test_visit_order_col_major`, `test_visit_order_both_orders_3d`,
  `test_nonzero_row_major_order` exist. Residual: the stale device pair in the
  `unique_*` entry (Me3).

New `todo` rows

- `lib.rs` (`DeviceCpu` alias undocumented under both cfg arms), row 98 (26
  `pub fn` in `tensorbase.rs`, all undocumented), row 99 (14 undocumented
  traits in `creation.rs`). Counts verified. They are honest, correctly tiered
  `minimal`, and should stay open; `DeviceCpu` and the `TensorAny` accessors
  are cheap one-liners worth doing in a follow-up.

## 7. Commit verdict

- Blockers: M1 (one-line test fix) and M2 (lead decision A or B; B is a
  two-row CSV edit plus a decision-log entry).
- Fix in the same commit (doc-only): Me2, Me3, and the note corrections of
  Me1; adding the 57 headers is optional but recommended.
- After those, the C3 group is committable as "hand-written anchors migrated";
  it is not committable as "core full-tier surface complete" while rows 57 and
  63 keep `done` with the generated `rt::` anchors undocumented.
- No runtime, signature, export, Cargo, CI, book, or facade change was found in
  the diff.

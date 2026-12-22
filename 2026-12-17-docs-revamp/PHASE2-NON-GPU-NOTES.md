# Phase 2 non-GPU package: writer notes

Author: MiniMax-M4 authored-doc writer (`phase2-nongpu-writer`), working directly in
`/home/a/rstsr_pack/rstsr` on branch `261217/docs-revamp`, base HEAD `f9519031`
(plus the unrelated sidebar commit `3fcb06a4` made by the separate sidebar scout).
No commit, push, rebase, fetch, or worktree was performed by this writer; the lead
reviews, validates, and makes the single non-GPU Phase 2 commit.

Status: all nine non-GPU packages authored in EN and zh-hans; the consolidated
semantic and readability review round is applied (section 7); gates re-run
(section 5).

## 1. Bounded paths (exact)

Tracked files this package created or edited (nothing else):

English book pages (`book/docs/`):

| Path | Package | Action |
| --- | --- | --- |
| `fundamentals/02-structure_and_ownership.mdx` | 2B | new subsection `### Tensor and device conversion {#tensor-and-device-conversion}`; link to 08 and 09 |
| `fundamentals/03-tensor_rust_conversion.mdx` | 2I | corrected `to_vec`/`into_vec` and `raw` claims, rewrote the `&Vec<T>` footnote, added `## Backing Storage and the Logical Tensor {#storage-vs-logical}`, `## Ownership and Lifetimes of Manual Views {#manual-view-lifetimes}`, `## DLPack and Other Interop {#dlpack-interop}` |
| `fundamentals/04-indexing.mdx` | 2A | refined the advanced-indexing contract bullets, added `## Advanced Indexing {#advanced-indexing}` with five listings |
| `fundamentals/05-arithmetics_and_broadcasting.mdx` | 2H | corrected the order warning and the NumPy-rule sentence, added eight broadcasting/stacked subsections, demoted the two chemistry examples under `### Worked examples under row-major` |
| `fundamentals/07-device_selection.mdx` | 2B, 2C, 2G | qualified the host-pair conversion sentence, added navigation links to 02 subsection, 08, and 10 |
| `order-issue.mdx` | 2C | corrected the over-broad prohibition, removed the "cost-free" wording, linked to 08 |
| `fundamentals/08-device_order_interoperability.mdx` | 2C | new page |
| `fundamentals/09-ownership_and_signature_techniques.mdx` | 2D | new page |
| `fundamentals/10-cpu_threading_and_parallel_blas.mdx` | 2G | new page |
| `fundamentals/11-reusing_storage_and_organizing_operations.mdx` | 2J | new page |

zh-hans mirrors, same relative paths under
`book/i18n/zh-hans/docusaurus-plugin-content-docs/current/`.

Added by the review-fix round (navigation finding L11), each with a zh-hans
counterpart, so the package now touches 32 tracked files:

| Path | Package | Action |
| --- | --- | --- |
| `fundamentals/index.mdx` | navigation | the intro sentence now covers device choice, ownership, order, threading, and reusable workflows; metadata date `2026-12-19` |
| `reference/index.mdx` | navigation | the book-reference list routes to 08, 10, and 11; metadata date `2026-12-19` |

Listing sources (`book/listings/features-default/tests/`):

| Path | Package | Action |
| --- | --- | --- |
| `indexing.rs` | 2A | appended 5 tests / anchors (`adv_index_*`) |
| `structure_and_ownership.rs` | 2B | appended 6 tests / anchors (`device_conv_*`) |
| `device_order_interop.rs` | 2C | new file; 7 tests after the review round merged the outbound and return listings into `order_interop_02` and removed `order_interop_03` |
| `ownership_techniques.rs` | 2D | new file, 8 tests / anchors (`own_*`) |
| `cpu_threading.rs` | 2G | new file, 7 tests / anchors (`thread_*`) |
| `arithmetics_and_broadcasting.rs` | 2H | appended 8 tests / anchors (`bcast_*`); no existing anchor modified |
| `tensor_rust_conversion.rs` | 2I | appended 4 tests / anchors (`raw_*`); no existing anchor modified |
| `efficient_workflows.rs` | 2J | new file, 6 tests / anchors (`workflow_*`) |

Explicitly out of scope and untouched: GPU packages 2E/2F and every GPU page;
`book/sidebars.js`, `book/sidebars-dev.js` (reserved for the sidebar scout);
`book/Cargo.toml`, `book/Cargo.lock`; every `rstsr-*` crate source, rustdoc, and CI
file. No `.mdx` file outside the table above was edited.

## 2. Environment and gates

- The book listing workspace resolves `rstsr` **0.10.4** from crates.io
  (`book/Cargo.lock`); the working tree is `0.11.0-alpha.1` plus documentation
  commits. Every executable claim was verified against 0.10.4 and source-checked at
  HEAD; the version differences found are recorded in section 4.
- Focused listing command (from `book/`):
  `RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 RUSTFLAGS="-l openblas -l gomp -l lapack" cargo test -p features-default --test <stem> -- --nocapture --test-threads=1`
- Every new or changed visible example has its assertions before the first
  `println!` inside its anchor; the `// output:` comments are the executed stdout.

## 3. Nested workers and reports

All nested agents were `deepseek-account/deepseek-flash` at reasoning effort `high`;
none used `max`. Each had a disjoint listing-file scope and wrote no `.mdx` prose.

| Worker | Scope | Report |
| --- | --- | --- |
| `w-2a-indexing` | `indexing.rs` | `PHASE2-NON-GPU-SCOUT-2A.md` |
| `w-2bc-conversion` | `structure_and_ownership.rs`, `device_order_interop.rs` | `PHASE2-NON-GPU-SCOUT-2BC.md` |
| `w-2d-ownership` | `ownership_techniques.rs` | `PHASE2-NON-GPU-SCOUT-2D.md` |
| `w-2g-threading` | `cpu_threading.rs` | `PHASE2-NON-GPU-SCOUT-2G.md` |
| `w-2h-broadcast` | `arithmetics_and_broadcasting.rs` | `PHASE2-NON-GPU-SCOUT-2H.md` |
| `w-2i-buffers` | `tensor_rust_conversion.rs` | `PHASE2-NON-GPU-SCOUT-2I.md` |
| `w-2j-workflows` | `efficient_workflows.rs` | `PHASE2-NON-GPU-SCOUT-2J.md` |

Each report carries `file:line` source evidence at HEAD and in the 0.10.4 registry
copy, the final anchor list with exact stdout, the HEAD-versus-0.10.4 differences,
and the uncertainties. This writer read the reports and the listing code before
writing prose; the prose, the page structure, the navigation, and the EN/zh-hans
translation were authored here.

## 4. Sources, corrections, and version differences that shaped the prose

1. **2C, the order-issue correction.** The binary-operation guard checks
   `same_device` (`rstsr-core/src/tensor/operators/op_binary_arithmetic.rs`, HEAD
   `:1586`, 0.10.4 `:304`), not tensor layout. `order-issue.mdx` therefore no longer
   says that row-major and column-major tensors cannot be combined; the new page
   shows a mixed-layout combination on one device value, a `DeviceMismatch` between
   two device values, and an `InvalidLayout` from broadcasting.
2. **2B, conversion semantics.** `to_device` / `into_device` / `change_device` take
   a `&device` argument, not a tuple; `into_device` always returns an owned tensor
   and gathers when the layout does not cover the storage, in the source iteration
   order. `to_layout` takes a `Layout` value, while `to_contig` / `into_contig` take
   a runtime `FlagOrder`; the prose says so.
3. **2B/2I, `to_vec` versus `to_raw`.** In 0.10.4 `to_vec` returns the backend raw
   type and `to_raw` does not exist; at HEAD `to_vec` returns a host `Vec<T>` and
   `to_raw` is the raw-buffer route. The listings use only `to_vec`, `into_vec`,
   `to_raw_f`, and `into_raw`, which behave identically on CPU in both versions. The
   page prose describes the current (0.11.0-alpha.1) surface; the page front matter
   already declares that version.
4. **2I, `TensorView::into_vec`.** Present at HEAD, absent in 0.10.4. The prose
   mentions it once as the current behavior; no listing depends on it.
5. **2I, DLPack.** `rstsr-cpu-dlpack` is behind the optional `dlpack` feature of the
   facade and is not in the book listing manifest or lock file. No dependency was
   added and no code anchor was created; the page has a bounded prose subsection
   and links to the crate documentation on GitHub (verified HTTP 200; a docs.rs URL
   could not be verified from this host).
6. **2H, result layout.** Elementwise binary results keep the contiguous axes of the
   operands and order the remaining axes by the device default order; creation
   functions, `stack`, and `concat` produce results contiguous in the device default
   order. The page states this instead of the simpler "results follow the default
   order".
7. **2G, the wrapper override.** A high-level matmul or linalg call sets and
   restores the BLAS width itself, so `with_blas_num_threads(n, || &a % &b)` does
   not confine it; the page says so and recommends a narrow pool instead.
8. **2G, printed widths.** The BLAS widths printed for high-level calls are the
   values RSTSR requests (the source rule), not an in-call read-back; the page says
   so. `thread_measure_01` output is host-specific, and the page says so.
9. **2A, precision of the contract bullets.** Integer index tensors must be `isize`;
   a bare host list indexes axis 0 only; tensor index arrays must be on the source
   device; a plain integer counts as an advanced indexer for grouping; equal extents
   can hide a displacement in the shape vector. The bullets and the new section were
   updated accordingly.

## 5. Validation actually run

- Focused listing runs for every new or modified listing file, with the command in
  section 2 and `--nocapture --test-threads=1`; every `// output:` block was compared
  with the executed stdout by the nested worker and re-verified here after the
  review round (per-test runs, `--exact --nocapture`): every new or changed anchor
  equals the executed stdout. The 15 mismatching tests are all pre-existing anchors
  (see open item 2).
- Full book listing suite (from `book/`, stable toolchain, `RSTSR_DEV=1`,
  `RUSTFLAGS="-l openblas -l gomp -l lapack"`, `--test-threads=1`):
  **16 test binaries, 123 tests, 0 failures** (arithmetics_and_broadcasting 14,
  common_functions 4, cpu_threading 7, device_order_interop 7, device_selection 5,
  efficient_workflows 6, indexing 16, installation 2, numpy_cheatsheet 5,
  order_issue 7, ownership_techniques 8, structure_and_ownership 10,
  tensor_creation 15, tensor_rust_conversion 15, welcome 1, why_rstsr 1).
  The count is one lower than the 124 of the first round because the review round
  merged the duplicated outbound and return listings into `order_interop_02` and
  removed `order_interop_03`; no assertion was dropped.
- `rustfmt` on the changed and new listing files only, with
  `--config wrap_comments=false`: applied to `indexing.rs`,
  `arithmetics_and_broadcasting.rs`, `structure_and_ownership.rs`,
  `device_order_interop.rs`, `ownership_techniques.rs`, `cpu_threading.rs`,
  `efficient_workflows.rs`, and `tensor_rust_conversion.rs`; all eight files are
  now clean under that configuration. `wrap_comments` is deliberately disabled:
  the repository configuration would rewrap and merge `// output:` lines, which
  must stay byte-identical to the executed stdout. One pre-existing anchor in
  `tensor_rust_conversion.rs` (`example_from_ref_by_scratch`) was reformatted by
  the same pass; no `// output:` comment changed anywhere.
- `npm run clear && npm run build` in `book/`: result recorded in section 6.
- `git diff --check`: clean. New files checked for trailing whitespace and final
  newline: clean. No em dash or en dash in any changed or new file. No local,
  trajectory, or RUAA reference in any changed or new line.
- Anchor cross-check: every `file=` / `anchor=` reference in every touched page
  resolves to an existing listing file and anchor; `order_interop_03` no longer
  exists in the listings and is referenced nowhere.

## 6. Build result and open items for the lead

- First build attempt failed with `ReferenceError: useBaseUrl is not defined` on the
  new 08 page, because the ferris overlay plugin inserts a `useBaseUrl` expression
  into pages that use `ferris=`. Both locales of page 08 now import
  `@docusaurus/useBaseUrl`, matching the existing pages that use ferris overlays.
- Build after the review round, `npm run clear && npm run build` in `book/`:
  `[SUCCESS] Generated static files in "build"` and `[SUCCESS] Generated static
  files in "build/zh-hans"`; no warning or error line in the build log. All twelve
  fundamentals pages render in both locales, the eight explicit heading ids
  (`tensor-and-device-conversion`, `advanced-indexing`, `storage-vs-logical`,
  `manual-view-lifetimes`, `dlpack-interop`, `broadcasting`,
  `result-layout-of-elementwise-operations`, `raw-ffi-example`) exist in the
  rendered EN and zh-hans HTML, and the two ferris overlays of page 08 render in
  both locales.
- Remaining open items for the lead (not fixed here, outside this package's file
  scope):
  1. `rstsr-core/src/docs/order_semantics.md:59-61` overstates the default-order
     rule for elementwise results. The book side is now consistent (pages 05, 07,
     08, and `order-issue`); the rustdoc sentence is a separate follow-up, as the
     semantic review decided.
  2. Pre-existing `// output:` comments of old anchors in `indexing.rs`,
     `structure_and_ownership.rs`, `arithmetics_and_broadcasting.rs`, and
     `tensor_rust_conversion.rs` do not equal the current stdout. Left untouched:
     the review explicitly excluded the legacy-output pass.
  3. Pre-existing anchors `to_vec`, `to_scalar`, and the `example_into_vec_*`
     anchors have assertions after their prints. Left untouched for the same
     reason.
  4. No GPU statement in this package was executed; the CPU-only listings make no
     GPU runtime claim.

## 7. Review-fix round: finding dispositions

Both reviews were read in full and every finding was applied in EN and zh-hans.
Listing changes were made by three nested `deepseek-account/deepseek-flash`
workers at reasoning effort `high` (`w-fix-ownership`, `w-fix-threading`,
`w-fix-listing-merge`), each with a disjoint file scope and no `.mdx` access.

| Finding | Disposition | What changed |
| --- | --- | --- |
| Semantic M1 | applied | Pages 08, `order-issue`, and 07 now state the elementwise result-layout rule (axes contiguous in both operands are kept, remaining axes follow the device default order) and link to the page-05 section, which received the explicit id `{#result-layout-of-elementwise-operations}`. |
| Semantic Me1 | applied | Page 08 says `into_contig` returns an owned tensor and copies for a view input. |
| Semantic Me2 / Kimi M2 | applied | The page-08 tool table gives `into_device` its own row, and the sentence after it says only explicit layout conversion and gathering forms can rearrange element storage. |
| Semantic Me3 | applied | Page 08 no longer refers to the older `order-issue` wording that this package deleted. |
| Semantic Me4 | applied | `07-device_selection.mdx` distinguishes creation/`stack`/`concat` results from elementwise results. |
| Semantic Me5 | applied | Page 09 states that the `allclose` defaults (`rtol = 1e-5`, `atol = 1e-8`) exist for `f64` only. |
| Semantic Me6 | applied | Page 04 states that indexed axes are replaced by the broadcast shape and unindexed axes are carried over. |
| Semantic L1 | applied | Page 11 points the packed-triangle order to `pack_tri` in the API documentation instead of `order-issue`. |
| Semantic L2 / Kimi M4 | applied | Page 09 says borrowing forms allocate while a consuming form may reuse a compatible owned buffer, and reserves the copy for a genuinely borrowed source; `own_no_redundant_to_owned_01` now consumes the owned sum with `into_shape` and keeps a separate borrowed-view copy case. |
| Semantic L3 | applied | Page 05 qualifies the stacked broadcasting sentence with the row-major default. |
| Semantic L4 | applied | `cpu_threading.rs` no longer assumes four rayon workers or an uncapped OpenBLAS read-back; the asserted rule is unchanged and the read-back is asserted to be at most the requested width. |
| Semantic L5 | applied | The printed branch lines now read `batch rule selects ... (source rule)`, and page 10 says the branch values are source-derived. |
| Semantic L6 | applied | `ownership_techniques.rs` output-comment continuation rows now match stdout. |
| Semantic L7 | applied | The `unsafe` pointer block in `own_view_only_01` is replaced by `offset()` plus a safe pointer comparison. |
| Semantic L8 / Kimi m2 | applied | Page 03 says "three families of routes". |
| Semantic L9 | applied | Page 03 names `into_shared_dlpack_f` as the step that produces the shared representation. |
| Semantic L10 / Kimi m4 | applied | Page 09 says a view creation does not copy elements and only handles layout metadata. |
| Semantic L11 | applied | `fundamentals/index.mdx` and `reference/index.mdx` (both locales) route to the new pages; dates set to `2026-12-19`. |
| Kimi M1 | applied | Page 11 no longer recommends an uninitialized buffer; it requires a safely initialized scratch tensor. |
| Kimi M3 | applied | Same as semantic M1. |
| Kimi M5 | applied | The zh-hans page 03 bullet now names the `to_raw` / `into_raw` route before the two-route explanation. |
| Kimi m1 | applied | Page 03 moves the buffer-plus-layout model, the route summary, and the FFI checklist before the Cholesky warning, which is now the advanced application; the duplicated predicate paragraph was removed from the warning. |
| Kimi m3 | applied | `bcast_dedicated_01` now teaches both operands carrying the batch axis, so it no longer repeats `bcast_stacked_01`. |
| Kimi m5 | applied | The outbound-compute-return journey is one listing (`order_interop_02`); `order_interop_03` was removed and page 08 restructured around the single journey. |
| Double H1 on EN page 03 | applied | The stray first H1 was removed; EN and zh-hans now have one H1 each. |

Version evidence for the round: the listing crate still resolves `rstsr` 0.10.4, and
every behavior asserted by the reworked listings (`into_shape` reuse of an owned
buffer, `into_contig` ownership, `pack_tri` placement, the BLAS width rule) was
source-checked at HEAD `3fcb06a4` and executed against 0.10.4.

## 8. Final bounded delta (after the second review round)

Four corrections were requested; all are applied in EN and zh-hans, with no other
change.

| Request | Disposition | What changed |
| --- | --- | --- |
| Any of the three device-move forms may copy | applied | Page 08 (both locales) now says that any of `to_device`, `change_device`, and `into_device` may copy elements when the route requires another representation, for example a transfer to another device family, and that `into_device` additionally gathers the visible elements when a partial layout does not cover its storage. The sentence no longer calls `into_device` the only device-move form that may copy. |
| Remove the representation qualifier on the `change_device` / `to_device` row | applied | The table row now reads "the layout of the tensor and its logical values: the result layout is the input layout, never the target device default order", which is the contract stated on `TensorDeviceChangeAPI` (`rstsr-core/src/tensor/device_conversion.rs:13-40`). |
| `change_device` is not universally owned | applied | Page 08 now says that `change_device` returns the representation the device pair provides (same kind inside one device family, owned buffer on the target device for a transfer), that the listing's owned input on an intra-family route gives an owned result, and that a view input on such a route stays a view. |
| Four workers are four tasks on a two-thread pool | applied | `thread_oversubscribe_01` renames the variable to `tasks`, asserts `pool_width == 2` and `tasks > pool_width`, and prints "4 tasks x 2 BLAS threads on a 2-thread pool: at most 2 calls at once, 4 BLAS threads requested" and the matching outer-parallel line. The width-2 assertions are preserved, and page 10 (both locales) states that at most two calls run at once and at most four BLAS threads are requested concurrently. |

Evidence for the conversion contract: `rstsr-core/src/tensor/device_conversion.rs:13-40`
(`Repr`, `ReprTo`, "the result layout never follows the target device default order:
it is the input layout, or, for `into_device` on a host device pair whose layout does
not cover the storage, the gathered `TensorIterOrder::K` layout").

Validation for this delta: focused `cpu_threading` listing (7 passed, 0 failed, with
the three reworded output lines equal to the executed stdout), `rustfmt
--config wrap_comments=false` clean on that file, bilingual book build, and
`git diff --check` clean. The full 123-test suite is left to the lead.

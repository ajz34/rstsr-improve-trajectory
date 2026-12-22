# Main-update rebase scout report

- Date: 2026-12-18
- Repository: `/home/a/rstsr_pack/rstsr` (read-only inspection)
- Branch: `261217/docs-revamp`, HEAD `919bf70e43f845fa219b6caf4c27a6f471d17322`
- Old pin / merge-base: `bc55b5b4e8efd75be1b99155d507ed85d8c31d7e`
- Incoming `origin/main`: `34914659fb5077b13de214f147a737f81c8eae2e`
- Branch commits: 10; incoming commits: 7; branch ahead 10 / behind 7 at scout time
- Read-only constraints honored: no edits, checkout, rebase, commit, fetch, push, or archived-branch inspection. No inspection of the rejected G4 prototype. Working tree remained clean.
- Conflict evidence source: read-only `git merge-tree bc55b5b4 919bf70e 34914659` plus direct diffs/source reads of both sides.

## Verdict

**Rebase-ready after resolving 2 textual conflicts and applying the bounded EN/ZH documentation corrections below.** No source, Cargo, test, runtime, or policy blocker was found. Do not take either side wholesale on the two conflicting documentation files: both current sides contain a stale `lstsq` availability statement, and the correct merged text is a small manual edit.

---

## 1. Textual rebase conflicts

`git merge-tree` reports integrated conflicts in exactly two files. `rstsr-linalg-traits/src/traits_def.rs` is changed on both sides but merges cleanly; it must be verified after rebase rather than conflict-resolved.

| File | Likely conflict point | Correct merge intent |
|---|---|---|
| `rstsr/src/docs/cheatsheet_linalg.md` (branch lines 100-115; incoming `d93970ee`) | Incoming rewrites the old `lstsq` bullet inside `## DeviceFaer backend notes`. Branch `ed90ff85` deletes that detailed section and replaces it with the compact `## Backend notes` section. Branch `39cecef0` only changes the adjacent `vector_norm` table row and should apply cleanly, but it touches the same table. | Keep the branch's `## Backend notes` structure and scope disclaimer. Do not re-import incoming's old detailed ownership/rescaling/`rcond` paragraphs. Move `lstsq` out of the "Implemented by the CPU BLAS devices only" list into the "Absent from `DeviceFaer`, implemented by the CPU BLAS devices and CUDA/HIP" group (or a short dedicated bullet), with an optional concise normal-range composite cue. `schur` and the matrix functions remain CPU-BLAS-only. |
| `rstsr/src/docs/array_api_standard_extension.md` (branch lines 55-57; incoming `d93970ee`) | Incoming edits the `lstsq` note; branch `ed90ff85` expands the same bullet with CPU BLAS/CUDA/HIP availability details and generalizes device families. | Keep the branch's expanded device-map style and compactness. Replace "implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry)" with CPU BLAS **and CUDA/HIP**, noting the CUDA/HIP normal-range thin-`GESVD` + matmul composite (not a vendor `GELSD` driver) and that `DeviceFaer` still has no entry. |

### Clean overlap to verify

- `rstsr-linalg-traits/src/traits_def.rs`: branch restructures the generated linalg dispatch families and Eigh/eigvalsh docs; incoming `d93970ee` adds a `# Device notes` section to the hand-written `LstsqResult` doc. Three-way merge is clean. **Retain incoming's `Device notes`** (host `S` readback, zero-size behavior, normal-range exclusions, and the pointer to the CUDA linalg docs) alongside the branch's changes; do not drop it during conflict cleanup.

### Expected conflict replay point

- Expected when replaying branch commit `ed90ff85` (`docs: polish core and facade API pages`), which rewrites both backend-notes sections.
- `rstsr/src/docs/cheatsheet_linalg.md` is also touched earlier by `39cecef0` only on the adjacent `vector_norm` row; that edit should auto-merge cleanly. Verify it after rebase.

---

## 2. Required EN/ZH corrections missed by Git (semantic conflicts)

Incoming adds CUDA/HIP support for sorting, searching, set operations, and `lstsq` without touching the book pages. The branch's rebuilding commits (`64150070` and `ed90ff85`) introduced device-coverage claims that are now false. The following are **required** corrections.

### 2.1 Book NumPy cheatsheet: three stale "host CPU devices only" claims

Both English and zh-hans copies were rebuilt by the branch. Fix both.

- EN: `book/docs/numpy-cheatsheet.mdx`
- ZH: `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/numpy-cheatsheet.mdx`

| Location | Current false claim | Required correction | Source evidence |
|---|---|---|---|
| EN line 564 / ZH line 564 (Sorting) | `Device coverage: host CPU devices only (no CUDA/HIP)` | Use "mixed": `sort` and `argsort` are now implemented on CUDA/HIP for the sortable dtype set, while `sort_custom` / `argsort_custom` remain host-CPU only. Public `sort`/`argsort` wrappers still decline complex. | Incoming `d1682374`; `crates-device/rstsr-cuda/src/sort_ops.rs` module docs in `34914659`; `OpSortCustomAPI` docs in incoming `rstsr-core/src/operators/sorting.rs` ("CUDA/HIP device backends do not implement this trait"); `rstsr-hip/support.md` sorting section. |
| EN line 576 / ZH line 576 (Searching) | `Device coverage: mixed; \`searchsorted\` is host CPU devices only (no CUDA/HIP)` | Remove the CPU-only assertion: `searchsorted` is implemented on CUDA/HIP for the sortable dtypes, including complex, with a host `sorter`; `i128`/`u128` and custom types remain CPU-only. | Incoming `b2d8e0b0`; `OpSearchSortedAPI` `# Dtypes` in incoming `rstsr-core/src/operators/searching.rs`; `rstsr-hip/support.md` searchsorted section. |
| EN line 588 / ZH line 588 (Unique and set) | `Device coverage: host CPU devices only (no CUDA/HIP)` | Use "mixed": `unique_*` and `isin` are implemented on CUDA/HIP for the sortable dtypes (complex included); custom `PartialEq` types and `i128`/`u128` remain host-CPU only. | Incoming `087eacf3` and `34914659`; `rstsr-hip/support.md` unique/isin sections; incoming `rstsr-core/tests/tracking/numpy_differences.md`. |

Suggested EN wording (finalizer may polish, but keep the facts):

- Sorting line 564:
  `Device coverage: mixed; \`sort\` and \`argsort\` are implemented on CUDA/HIP for the sortable dtypes (public wrappers still decline complex); \`sort_custom\` and \`argsort_custom\` are host CPU devices only; see [API docs](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html).`
- Searching line 576:
  `Device coverage: mixed; \`searchsorted\` is implemented on CUDA/HIP for the sortable dtypes (complex included; \`i128\`/\`u128\` and custom types remain CPU-only); see [API docs](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html).`
- Unique/set line 588:
  `Device coverage: mixed; \`unique_*\` and \`isin\` are implemented on CUDA/HIP for the sortable dtypes (complex included; custom \`PartialEq\` types and \`i128\`/\`u128\` remain host CPU only); see [API docs](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html).`

Suggested ZH wording:

- Sorting line 564:
  `设备覆盖：混合；\`sort\` 与 \`argsort\` 在 CUDA/HIP 上对可排序 dtype 有实现（公开包装仍拒绝复数）；\`sort_custom\` 与 \`argsort_custom\` 仅支持主机 CPU 设备；见 [API 文档](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html)。`
- Searching line 576:
  `设备覆盖：混合；\`searchsorted\` 在 CUDA/HIP 上对可排序 dtype 有实现（包含复数；\`i128\`/\`u128\` 与自定义类型仍仅支持 CPU）；见 [API 文档](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html)。`
- Unique/set line 588:
  `设备覆盖：混合；\`unique_*\` 与 \`isin\` 在 CUDA/HIP 上对可排序 dtype 有实现（包含复数；自定义 \`PartialEq\` 类型与 \`i128\`/\`u128\` 仍仅支持主机 CPU）；见 [API 文档](https://docs.rs/rstsr/latest/rstsr/api_specification/index.html)。`

### 2.2 Two linalg rustdoc pages in the conflict set

These are both textual conflicts and semantic corrections; resolve them as described in section 1.

1. `rstsr/src/docs/cheatsheet_linalg.md`
   - Current branch text (lines 103-106) lists `lstsq` under "Implemented by the CPU BLAS devices only (no `DeviceFaer` or CUDA/HIP entry)".
   - Required: move `lstsq` to CPU BLAS + CUDA/HIP (it remains absent from `DeviceFaer`); keep `schur`, `sqrtm`/`logm`/`funm`/`fractional_matrix_power`, `expm`, and the trigonometric/hyperbolic matrix functions in the CPU-BLAS-only group.
   - A short parenthetical such as "CUDA/HIP: normal-range thin-`GESVD` + matmul composite" is appropriate if kept to the page's scope. Do not import incoming's detailed rescaling/residual/ownership prose.
   - Evidence: incoming `d93970ee`; `crates-device/rstsr-cuda/src/linalg/doc.md` section "The `lstsq` composite route" and `crates-device/rstsr-cuda/src/linalg/hip-doc.md` in `34914659`; incoming `# Device notes` on `LstsqResult`.

2. `rstsr/src/docs/array_api_standard_extension.md`
   - Current branch text (lines 55-57) says `lstsq` is "implemented by the CPU BLAS devices only (there is no `DeviceFaer` or CUDA/HIP entry)".
   - Required: say it is implemented by the CPU BLAS devices and CUDA/HIP (CUDA/HIP as a normal-range thin-`GESVD` + matmul composite, not a vendor `GELSD` driver), with no `DeviceFaer` entry.
   - Evidence: same as above, plus incoming `d93970ee`'s own note update.

### 2.3 Lower-severity precision fix: overbroad ordering sentence (recommended)

- EN line 156 / ZH line 156: "Gather order and duplicate-index winners follow the device default order."
- Incoming `rstsr-core/src/docs/order_semantics.md` and `numpy_differences.md` now state that `put_along_axis` writes each rest line serially so the **last occurrence along the indexed axis wins in either device order**; it is not a device-traversal-order winner. `array_index_assign`, `index_put`, and array-valued `mask_assign` still follow device-order last-write-wins. Incoming `6c737534` and `5abc5712` document this.
- Recommendation: scope the sentence to gather order and the device-order duplicate-winner operations, e.g.:
  `Gather order, and duplicate-index winners in \`array_index_assign\`, \`index_put\`, and array-valued \`mask_assign\`, follow the device default order; \`put_along_axis\` takes the last occurrence along the indexed axis in either order.`
- Chinese suggestion:
  `收集顺序，以及 \`array_index_assign\`、\`index_put\` 与数组值 \`mask_assign\` 的重复索引胜出项遵循设备默认顺序；\`put_along_axis\` 在任一顺序下都取被索引轴上的最后一次出现。`
- This is a recommended precision fix, not a rebase blocker: the broad sentence sits under "Element and slice indexing" before `put_along_axis`, and the `a[idx] = value` row at EN line 179 remains correct. If triage treats the sentence as gather-only, it may be left for a later pass.

---

## 3. Cleared claims (no required change)

These were explicitly checked and remain accurate after incoming changes.

### Core docs and incoming behavior

- **Broadcast-assignment fix (`5abc5712`):** branch docs do not claim the old symmetric/enlarging assignment behavior.
  - `book/docs/numpy-cheatsheet.mdx` rows for `a[:, 3] = b`, `a[idx] = value`, `a[mask] = value`, and `np.fill_diagonal` remain compatible with destination-bound assignment: `mask_assign` strict post-broadcast shape, `array_index_assign` device-order last-write-wins, and `np.fill_diagonal`'s `assign` needing `d` broadcastable to the diagonal length are all still accurate.
  - `np.broadcast_shapes` left-alignment under `ColMajor` matches the mirror frontier rule in incoming `order_semantics.md`.
  - `book/docs/fundamentals/04-indexing.mdx` and `05-arithmetics_and_broadcasting.mdx` do not contradict incoming `basic_indexing.md`/`order_semantics.md`; only optional coverage of destination-bound frontier details is absent.
- **Incoming `order_semantics.md` additions:** branch links to `order_semantics` from linalg docs remain valid. This is separate from the optional line-156 precision fix above.
- **`take_along_axis` / `put_along_axis` CUDA/HIP support (`6c737534`):** no branch statement claims these are CPU-only. `numpy-cheatsheet.mdx` rows and `04-indexing.mdx`'s helper list remain true. Optional only: add `put_along_axis` to the helper list and mention the strict indices-shape/exact-values-broadcast rule in the cheatsheet row.
- **`numpy-cheatsheet.mdx` other device-coverage lines:** EN/ZH line 522 (`custom folds` host CPU only) and line 970 (`rt::sci`/`rt::dlpack` host CPU only) remain true. The linalg row for `lstsq` in the book cheatsheet has no CPU-only device claim; its "conditional" status and result description remain accurate.
- **Other pages:** `book/docs/quickstart.mdx`, `book/docs/reference/index.mdx`, `book/docs/index.mdx`, `book/docs/for-numpy.mdx`, `book/docs/warning.mdx`, `book/docs/why-rstsr.mdx`, `book/docs/order-issue.mdx`, `book/docs/fundamentals/00-installation.mdx`, `02-structure_and_ownership.mdx`, `03-tensor_rust_conversion.mdx`, and `06-common_functions.mdx` were reviewed for material claims; no false statement found.
  - `for-numpy.mdx` footnotes on generalized `eigh` and eigenvector write-back remain true.
  - `06-common_functions.mdx` still correctly says CPU BLAS/Faer/CUDA/HIP implement `rt::linalg`, BLAS/LAPACK devices implement the largest set, and matrix functions (`expm`/`logm`/`sqrtm`) are BLAS-only. It does not enumerate `lstsq`; adding CUDA/HIP `lstsq` there would be optional coverage, not a correction.
  - `readme.md` / `rstsr/readme.md` / `PYPI-README.md` roadmap line "wider device coverage for the ones that are BLAS-only today" remains a valid future goal; no edit required.
- **Core API/status docs:** `rstsr-core/src/docs/api_specification.md` and `array_api_standard.md` branch changes are unaffected by incoming `take/put`, sort/search/unique/isin, or `lstsq`; neither page makes a now-false CUDA/HIP capability claim. Incoming `array_api_standard_extension.md` and `cheatsheet_linalg.md` changes are the only incoming touches to these branch-authored linalg status pages.
- **Linalg families other than `lstsq`:** incoming adds only `lstsq` on the linalg side. Branch statements for `eigh`/`eigvalsh`, generalized eigenproblems, `solve_symmetric`, LU/LDL/Cholesky, `schur`, and matrix functions in `cheatsheet_linalg.md` and `array_api_standard_extension.md` remain accurate.
- **CUDA/HIP absences still valid:** the branch's remaining "CPU-only" statements for `schur`, matrix functions, generalized `eig`/`eigvals`, and comparator-based sorting remain true after incoming.

### Adaptive API policy versus incoming skill/ADR changes

- **No contradiction; no policy edits required.**
- Incoming changes to `rstsr-agents/adr/adr-0013-cuda-linalg-tier.md`, `rstsr-agents/skills/cuda-linalg-translation/SKILL.md`, and `rstsr-agents/skills/driver-translation-parity/SKILL.md` concern the CUDA/HIP `lstsq` composite exception, contributor evidence, and translation rules. They do not alter `api-doc-conventions` scope or its separation of authored caller contracts from CI/test inventories.
- Incoming's `# Device notes` on `LstsqResult` is consistent with branch policy in substance: host `S` read count and normal-range exclusions are caller-visible contracts; it includes no test inventory or CI evidence.
- `family:lstsq` remains `todo` and `type:LstsqResult` remains `partial` in `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`; incoming's addition does not make the family documented, so no tracking status change is required on rebase. Optional future alignment when the `lstsq` family batch is documented: use the canonical `# Device support` heading and refresh the `type:LstsqResult` row.
- The only policy-driven effect on this rebase is conflict resolution: preserve the branch's compact backend-scope `cheatsheet_linalg.md` rather than re-importing incoming's old detailed per-function prose.
- The `cheatsheet_linalg.md` conflict is the point where incoming's old-style detailed `lstsq` bullet and the branch's adaptive documentation scope directly meet; the merge intent in section 1 is the policy-consistent resolution.

---

## 4. Exact finalizer instructions (after rebase)

1. **Resolve `rstsr/src/docs/cheatsheet_linalg.md`** while replaying `ed90ff85` (or whatever commit conflicts).
   - Keep the branch's `## Backend notes` structure and its "backend scope only" paragraph.
   - Move `lstsq` from the "Implemented by the CPU BLAS devices only" bullet to the "Absent from `DeviceFaer`, implemented by the CPU BLAS devices and CUDA/HIP" bullet, or add a short dedicated bullet placing it there.
   - Keep `schur`, `sqrtm`/`logm`/`funm`/`fractional_matrix_power`, `expm`, and `cosm`/`sinm`/`tanm`/`coshm`/`sinhm`/`tanhm` as CPU-BLAS-only.
   - Optionally include the concise CUDA/HIP normal-range composite cue; do **not** copy incoming's detailed rescaling/ownership/`rcond` text.
   - Do not blind-checkout either side: the branch side still says `lstsq` is CPU-only, and incoming side loses the branch's trust-repair structure.
2. **Resolve `rstsr/src/docs/array_api_standard_extension.md`**.
   - Keep the branch's expanded device mapping and compact note style.
   - Change the `lstsq` bullet to CPU BLAS + CUDA/HIP, with CUDA/HIP normal-range thin-`GESVD` + matmul composite and no `DeviceFaer` entry.
3. **Verify `rstsr-linalg-traits/src/traits_def.rs` auto-merge.**
   - Confirm the branch's generated-family docs and Eigh/eigvalsh changes are present.
   - Confirm incoming's `# Device notes` on `LstsqResult` is present and unmodified.
4. **Apply the EN/ZH cheatsheet corrections.**
   - EN `book/docs/numpy-cheatsheet.mdx` lines 564, 576, 588: replace the false CPU-only lines per section 2.1.
   - ZH `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/numpy-cheatsheet.mdx` lines 564, 576, 588: mirror the same corrections.
   - Ensure both languages state the same device facts and limitations.
   - Optional precision fix: scope EN/ZH line 156 per section 2.3.
5. **Do not make broad doc updates for the remaining incoming features.** Optional only:
   - Add `put_along_axis` to `04-indexing.mdx`'s helper list and/or its strict indices-shape/values-broadcast caveat to the cheatsheet row.
   - Mention `lstsq` CUDA/HIP capability in `06-common_functions.mdx`.
   - Align `# Device notes` to `# Device support` and refresh tracking when the `lstsq` family is documented later.
   - Leave `for-numpy`, `quickstart`, `reference`, `readme`/`rstsr/readme`/`PYPI-README`, core `array_api_standard.md`/`api_specification.md`, order-issue, and warning pages unchanged for this rebase.
6. **Validation after edits:** run `git diff --check`, the focused rustdoc/book documentation builds for the touched pages, and the existing linalg/cheatsheet tests if the project's rebase validation calls for them. No source or test-code changes are required by this scout report.
7. **Do not investigate or revive the rejected G4 prototype.**

---

## 5. Evidence appendix

### Commit ranges

- Branch: `bac97ba6`, `7e88c4fc`, `64150070`, `39cecef0`, `64458bd8`, `e3827d62`, `ed90ff85`, `a0002a4d`, `6c9d958c`, `919bf70e`.
- Incoming main: `6c737534` (take/put along axis), `d93970ee` (CUDA/HIP `lstsq` via GESVD), `d1682374` (stable sort/argsort), `b2d8e0b0` (searchsorted), `087eacf3` (isin), `5abc5712` (broadcast assignment destination-bound), `34914659` (unique family).

### Files overlapping both diffs

`git diff --name-only bc55b5b4..919bf70e` intersected with `bc55b5b4..34914659` yields exactly:

- `rstsr-linalg-traits/src/traits_def.rs` — clean merge, incoming adds `LstsqResult` device notes; branch restructures dispatch/Eigh docs.
- `rstsr/src/docs/array_api_standard_extension.md` — textual conflict on `lstsq` bullet.
- `rstsr/src/docs/cheatsheet_linalg.md` — textual conflict on backend notes.

### Incoming capability evidence used for corrections

- Sorting/argsort: `crates-device/rstsr-cuda/src/sort_ops.rs`, `crates-device/rstsr-cuda/src/sort_ops.rs` module and trait docs, `rstsr-core/src/operators/sorting.rs` (`OpSortAPI`, `OpArgSortAPI`, `OpSortCustomAPI`), `crates-device/rstsr-hip/support.md` (17 `CudaSortCmp`/`HipSortCmp` dtypes; public wrappers decline complex; comparator forms compile-time absent on CUDA/HIP), `crates-device/rstsr-cuda/tests/README.md`, `crates-device/rstsr-cuda/tests/entry_row_cuda.rs`, `crates-device/rstsr-hip/tests/entry_row_hip.rs`, `entry_develop::test_sorting`; commit `d1682374`.
- Searchsorted: `rstsr-core/src/operators/searching.rs` (`OpSearchSortedAPI` `# Dtypes`, sorter upload contract), `crates-device/rstsr-cuda/src/search_ops.rs`, `rstsr-hip/support.md` (17 sortable dtypes, complex accepted, host sorter, no `i128`/`u128`/custom types), `entry_develop::test_searching`; commit `b2d8e0b0`.
- Unique/isin: `rstsr-core/src/operators/set.rs`, `rstsr-core/src/tensor/set.rs`, `rstsr-core/tests/tracking/numpy_differences.md`, `crates-device/rstsr-hip/support.md` (17 sortable dtypes, custom `PartialEq`/`i128`/`u128` CPU-only), `entry_develop::test_unique`/`test_isin`; commits `087eacf3`, `34914659`.
- `lstsq`: `crates-device/rstsr-cuda/src/linalg/doc.md` section "The `lstsq` composite route", `crates-device/rstsr-cuda/src/linalg/hip-doc.md`, `rstsr-linalg-traits/src/traits_def.rs` new `LstsqResult` device notes, `rstsr-hip/support.md`; commit `d93970ee`. Contract: normal-range thin `GESVD` + device matmul; no vendor `GELSD`; no rescaling; `rcond` cutoff/guard rules; one host `S` read per non-zero slice (four under `linalg_check_info`); zero-size/empty batches do no GESVD or host copy; no failure rollback.
- Take/put and order semantics: `rstsr-core/src/docs/order_semantics.md`, `rstsr-core/tests/tracking/numpy_differences.md`, `crates-device/rstsr-hip/support.md`; commits `6c737534`, `5abc5712`. `put_along_axis` duplicate winner is last occurrence along the indexed axis in either device order; lower-rank values align from trailing axes under RowMajor and leading axes under ColMajor; `array_index_assign`/`index_put`/array-valued `mask_assign` keep device-order last-write-wins; assignment is destination-bound with the RowMajor leading-unit / ColMajor trailing-unit frontier rule.
- `array_index`/basic indexing: `rstsr-core/src/docs/basic_indexing.md` and `numpy_differences.md`; no branch statement contradicts the destination-bound rule.

### Merge-tree result summary

- Conflict markers appeared only in `rstsr/src/docs/array_api_standard_extension.md` and `rstsr/src/docs/cheatsheet_linalg.md`.
- `rstsr-linalg-traits/src/traits_def.rs` was listed as changed on both sides but produced no conflict markers; its incoming `LstsqResult` device-note hunk is clean.
- No other files contain textual conflicts.

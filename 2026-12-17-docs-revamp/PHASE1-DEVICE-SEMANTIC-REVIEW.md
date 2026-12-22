# Phase 1 device guide: independent semantic review

Reviewer: GLM-5.4 (`phase1-device-glm`), 2026-12-19.
Scope: RSTSR `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD
`16139361`, plus exactly the seven uncommitted bounded files (verified with
`git status --porcelain`: 4 modified navigation files, 3 new files).
Read-only on RSTSR: no commit, fetch, GPU, nested writer, or edit. HEAD and
`book/Cargo.lock` were re-checked unchanged after the review. Test runs used
scratch target directories under `/tmp` (`--locked --offline` for the in-tree
listing).

Inputs read: `PHASE1-DEVICE-GUIDE.md`, `PHASE1-DEVICE-GUIDE-NOTES.md`, both
locales of `07-device_selection.mdx`, `device_selection.rs`, the four
navigation diffs, and the writer's cited sources at HEAD, at the tag
`rstsr-v0.11.0-alpha.1`, and at `rstsr-v0.10.4`.

Abbreviations below: EN = `book/docs/fundamentals/07-device_selection.mdx`,
ZH = `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/07-device_selection.mdx`
(both 115 lines, same numbering), LS =
`book/listings/features-default/tests/device_selection.rs`, NOTES =
`PHASE1-DEVICE-GUIDE-NOTES.md`.

## Verdict

**CHANGES REQUIRED before commit: 0 Critical, 2 Major, 3 Medium, 6 Low.**

Every CPU behavior the page asserts is true at HEAD, at the published
`0.11.0-alpha.1`, and at `0.10.4`, and the listing proves it: I re-ran the
five tests against `rstsr 0.10.4` (in-tree listing, external target dir) and
against the published `rstsr 0.11.0-alpha.1` (scratch crate in `/tmp`); both
runs pass 5/5 with output identical to the `// output:` comments. No GPU or
runtime claim is overclaimed. The two Major items are a false generalization
about the serial device and prose that attributes statements to a section
that the linked docs.rs page does not contain in any published version. All
fixes are a few lines in the bounded files; after them plus a delta check the
package is committable.

## Critical

None.

## Major

### S1. "It is not a linear-algebra device" is false for `DeviceCpuSerial`

- EN:56, ZH:56
- Evidence: `rstsr-core/src/device_cpu_serial/linalg/{matmul,vecdot,outer,cross,tensordot}.rs`
  implement the Array API `linalg` family for `DeviceCpuSerial` (plus the
  `ext_linalg` forms). What the serial device lacks is every `rt::linalg`
  entry of `rstsr-linalg-traits`: `grep "for DeviceCpuSerial"` in
  `rstsr-linalg-traits/src` gives 0 hits at HEAD and at `rstsr-v0.10.4`. The
  sibling page already words this correctly at
  `book/docs/fundamentals/06-common_functions.mdx:147`.
- Why Major: a reader may conclude that `&a % &b` or `rt::linalg::vecdot`
  does not work on the default-free serial device.
- Fix EN:56, replace the last sentence with:
  "It implements none of the `rt::linalg` entries: for example, no form of `eigh` is available on `DeviceCpuSerial`. The Array API `linalg` functions of `rstsr-core`, such as `matmul` and `vecdot`, are available as naive serial implementations."
- Fix ZH:56, replace the last sentence with:
  "它不实现任何 `rt::linalg` 入口：例如 `DeviceCpuSerial` 上没有 `eigh` 的任何调用形式。`rstsr-core` 提供的 Array API `linalg` 函数 (如 `matmul` 与 `vecdot`) 在它上面以朴素的串行实现提供。"

### S2. The `eigh` link is described as containing a section no published page has

- EN:56, EN:113, ZH:56, ZH:113; NOTES:119-125 and 176-180
- Evidence: `https://docs.rs/rstsr/latest/rstsr/prelude/linalg/fn.eigh.html`
  resolves to 0.10.4 and shows only the signature (fetched). The versioned
  page `https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/prelude/linalg/fn.eigh.html`
  also shows only the signature (fetched). The "Device support" section exists
  only at HEAD: `rstsr-linalg-traits/src/docs/eigh.md:93-104`, added by
  `32a96cb9` on 2026-12-18, after the tag `rstsr-v0.11.0-alpha.1`
  (`3c850db4`, 2026-12-15), which has no `rstsr-linalg-traits/src/docs/` at
  all. So "the device-support section of `eigh` states/lists ..." is untrue at
  the link target in every published version, not only at `latest`.
- The underlying facts are true everywhere: at `rstsr-v0.10.4` the Faer
  `EighAPI` impls cover read-only, view and owned `a` only (no `TensorMut`,
  no `EighArgs`), and no `EighAPI<DeviceCpuSerial>` exists.
- Fix EN:113: "The API documentation of a function states which devices implement it; for example, see [`eigh`](https://docs.rs/rstsr/latest/rstsr/prelude/linalg/fn.eigh.html)." (drop the clause naming the section). The S1 replacement for EN:56 already removes the other attribution.
- Fix ZH:113: "函数的 API 文档会写明哪些设备实现了它，例如参见 [`eigh`](https://docs.rs/rstsr/latest/rstsr/prelude/linalg/fn.eigh.html)。"
- Do not add `#device-support` now. After the release that carries the
  exemplar docs, the anchor and the original wording can be restored.
- Same root cause as Kimi M1; independently confirmed, with the stronger
  evidence that version-pinning the URL would not help today.

## Medium

### S3. The device crate's `threading` module is not reachable as `rt::blas`

- EN:45, ZH:45
- Evidence: `rt::blas` is `rstsr_blas_traits::prelude`
  (`rstsr/src/prelude.rs:270`, `pub use rstsr_blas_traits::prelude as blas`), and
  that prelude flattens `rstsr-blas-traits`'s own `threading` module into the
  single trait `BlasThreadAPI`
  (`rstsr-blas-traits/src/prelude.rs:6`, `rstsr-blas-traits/src/threading.rs`).
  The device crate module with the backend-specific scope and free functions
  (`rstsr_openblas::threading::{set_num_threads,get_num_threads,with_num_threads}`,
  `threading.md`) lives only in the device crate; the six BLAS device crates
  have no `prelude` module and the facade re-exports only their device type.
- Fix EN:45: "It does not set the thread count of the BLAS library behind a CPU BLAS device. That is controlled separately through `BlasThreadAPI` on the device value (the trait is reachable as `rt::blas`), with the backend-specific scope documented in the `threading` module of the device crate, and by the environment variables of the library itself."
- Fix ZH:45: "它并不设置 CPU BLAS 设备背后那个 BLAS 库的线程数。后者需要单独通过设备值上的 `BlasThreadAPI` 控制 (该 trait 可通过 `rt::blas` 使用)，其后端相关的具体范围记录在设备 crate 的 `threading` 模块中，同时也会受到该库自身环境变量的影响。"

### S4. Installation does not describe CUDA toolkit requirements

- EN:78, ZH:78
- Evidence: `book/docs/fundamentals/00-installation.mdx` names the `cuda`,
  `hip` and `cuda-XXXXX` features (lines 104-105, 147) and the OpenBLAS +
  OpenMP runtime linking (lines 151-180), but contains no CUDA toolkit,
  `nvcc` or `CUDARC_CUDA_VERSION` text. "or a CUDA toolkit" therefore
  points readers to a page without that content.
- Fix EN:78: use "(for example the OpenBLAS library and an OpenMP runtime)" and
  end the sentence "..., and the per-backend detail, including the GPU
  requirements, lives in the device crate documentation linked in the table
  above."
- Fix ZH:78: "(例如 OpenBLAS 库与 OpenMP 运行时)" and "...与具体后端相关的细节 (包括 GPU 的要求) 则在上表所链接的设备 crate 文档中。"

### S5. Assertions follow the visible output in all three printing anchors

- LS:20-32 (`device_type_and_value`), LS:46-68 (`default_order`),
  LS:130-136 (`blas_device_value`); NOTES:114-115
- Evidence: each anchor prints first and asserts afterwards. The package gate
  says "assertions before visible output" (`PHASE1-DEVICE-GUIDE.md:38-39`),
  and NOTES:114-115 claims "every example carries assertions before the
  printed output is shown", which the code contradicts. Two printed facts are
  not asserted at all: the initial `C` at LS:46-47, and the stride
  `[3, 1]` at LS:130-133 (only indirectly pinned by `a[[1, 0]] == 3.0`).
- Fix: in each of the three anchors, move the shape, value and stride
  assertions above the first `println!` of that anchor, add
  `assert_eq!(device.default_order(), FlagOrder::C);` before LS:46 and
  `assert_eq!(a.stride(), &[3, 1]);` before LS:130, and keep the `// output:`
  comments beside their prints. Correct NOTES:114-115 afterwards.
- Same as Kimi M3; confirmed. The machine-checked evidence itself is sound,
  so this is an ordering and notes-accuracy fix, not a correctness one.

## Low

### S6. Bare `DeviceCuda::new(ordinal)` is not in scope from the prelude

- EN:43, ZH:43
- `DeviceCuda` is exported only under the backend namespaces
  (`rt::cuda::DeviceCuda`, `rstsr::cuda::prelude::DeviceCuda`;
  `rstsr/src/prelude.rs`), not at the `rstsr::prelude` root, as the table
  row at EN:33 already implies. Write `rt::cuda::DeviceCuda::new(ordinal)`
  and name `rt::hip::DeviceHip` for HIP.

### S7. "No further configuration" for the serial device

- EN:40, ZH:40
- It has one setting, the default order, which EN:82 then says every device
  accepts. Suggest: "It takes no thread count; its default order is its only
  setting." ZH: "它没有线程数参数；默认顺序是它唯一的设置项。"

### S8. "Whatever the two device values are" is slightly wider than the impls

- EN:107, ZH:107
- The re-homing pairs that exist are serial, Faer and the one CPU BLAS type
  with themselves and with each other (`device_cpu_serial/conversion.rs`,
  `device_faer/conversion.rs:188-227`,
  `rstsr-blas-traits/device_impl/conversion.rs:41-47`, the last two pairs
  behind the default `faer` feature). There is no conversion between two
  different BLAS backends, and `DeviceBLAS` exists only with exactly one BLAS
  feature on. Acceptable as written; optional precision.

### S9. Version coordination note, no text change in this package

- The published `0.11.0-alpha.1` has no `hip`/`hiptensor` facade feature, no
  `rstsr-hip` crate (crates.io: "crate `rstsr-hip` does not exist"), and no
  `eigh` device-support section; all three are HEAD-only
  (`crates-device/rstsr-hip` and the `hip` feature are absent at the tag).
  The front matter `0.11.0-alpha.1` follows the book-wide convention of
  copying the workspace version, which has not been bumped since the tag, so
  this is not a defect of this page; but the book must not be published ahead
  of a release that contains them, because `00-installation.mdx` tells
  readers to request `0.11.0-alpha.1` explicitly.
- `rstsr-hip` carries `[package.metadata.docs.rs]` with a `docs` feature
  (`crates-device/rstsr-hip/Cargo.toml`), so a docs.rs page will exist after
  that release; switch the table link at EN:34/ZH:34 to
  `https://docs.rs/rstsr-hip` then.

### S10. `order-issue.mdx` wording tension, no change here

- `book/docs/order-issue.mdx:46` says operations between row-major and
  column-major tensors "are prohibited". The source shows a `same_device`
  guard only where two device-bearing operands meet (binary operators,
  assignment, matmul, `where`, `clip`, indexing with device tensors,
  `broadcast_to`, `isin`, reductions of pairs; about 50 sites, for example
  `op_binary_common.rs:184`, `op_binary_arithmetic.rs:1586`,
  `matmul.rs:314`, `assignment.rs:266`), and never in `to_device`,
  `into_device`, `change_device`, layout-only or unary operations. The new
  page's narrower wording at EN:100/ZH:100 is the correct one and does not
  contradict the older page in a misleading way. Recommend a separate small
  task to narrow `order-issue.mdx:46`; out of this package's scope.

### S11. "Absent there" (EN:66, ZH:66)

- Semantically correct: compile-time absence (for example Faer has no
  `coshm`) versus a named run-time refusal (for example HIP `UnImplemented`).
  The ambiguity of "there" is readability; already recorded as Kimi m2.

## Claim-by-claim verification at HEAD

| Claim (EN line) | Evidence | Result |
| --- | --- | --- |
| `DeviceCpu` alias: `DeviceFaer` under `faer_as_default`, else `DeviceCpuSerial` (19) | `rstsr-core/src/lib.rs:45-55` | true |
| `Tensor<T, B = DeviceCpu, D = IxD>` (14) | `rstsr-core/src/tensorbase.rs:43` | true |
| Device-free constructors use `DeviceCpu` (19) | `rstsr-core/src/tensor/creation.rs:207-243, 2670-2692` (`&DeviceCpu::default()`) | true |
| `(shape, &device)` and `(shape, order, &device)` overloads (19, 87) | `creation.rs:191-205` (arange), `2621-2668` (zeros) | true |
| Ten device types, crates, features (25-34) | `rstsr/Cargo.toml:54-66`, `crates-device/*/src/lib.rs`, `crates-device/rstsr-hip/src/lib.rs:81` (`DeviceCuda as DeviceHip`), README table `readme.md:41-52` | true, same list as README |
| CPU BLAS device types in `rstsr::prelude` (36) | `rstsr/src/prelude.rs:54-64` | true |
| `DeviceCpuSerial::default()` derived (40) | `rstsr-core/src/device_cpu_serial/device.rs:6-9` | true |
| `DeviceFaer::new(n)`, `default()` = `new(0)`, 0 = current rayon count (41) | `device_faer/device.rs:14-18,42-46`; `feature_rayon/device.rs:49-53, 73-74` (`rayon::current_num_threads()`) | true |
| BLAS `new(n)` / `default()` = `new(0)` (42) | `rstsr-blas-traits/device_impl/device.rs:5-9,33-37`, symlinked by all six crates | true |
| `DeviceCuda::new(ordinal)`, `rt::cuda::device_f` (43) | `crates-device/rstsr-cuda/src/device.rs:48-57, 829-831` | true (see S6) |
| HIP same shape under `rt::hip` (43) | `device.rs` symlink in `rstsr-hip`, `DeviceHip` alias, `rt::hip` in `rstsr/src/prelude.rs` | true at HEAD only (S9) |
| `new(num_threads)` is the rayon pool, not BLAS threads (45) | `feature_rayon/device.rs:49-53`; `rstsr-blas-traits/src/threading.rs` | true, path imprecise (S3) |
| Serial: always built, no external library, no threading (56) | `pub mod device_cpu_serial;` unconditional; no `rstsr-linalg-traits` impl | true except the last sentence (S1) |
| Faer: default under `faer_as_default`; `eigh` no mutable, no builder form (57) | `rstsr/Cargo.toml:39`; `rstsr-linalg-traits/src/docs/eigh.md:98-99` | true |
| CPU BLAS: every `rt::linalg` entry (58) | all 41 `docs/*.md` "Device support" sections; `blas_impl/` covers all 41 | true |
| CUDA needs driver/toolkit supported by `cudarc`, `nvcc` or `CUDARC_CUDA_VERSION` (59) | `readme.md:60-69`; `rstsr-cuda/src/lib.rs` doc | true |
| HIP: loader-path runtime, shared through `hiprc`, Rust 1.88 vs 1.82 (60) | `crates-device/rstsr-hip/readme.md`, `Cargo.toml:6-7`, `readme.md:70-85` | true at HEAD only (S9) |
| `cuda` and `hip` together, separate namespaces (62) | `rstsr/Cargo.toml:64-68`; `rstsr-hip/support.md` "may be enabled together" | true at HEAD only (S9) |
| Default features `faer`, `faer_as_default`, no BLAS/GPU (74) | `rstsr/Cargo.toml:39` | true |
| Device crates with default features off; `linalg` needed for `rt::linalg` (75) | root `Cargo.toml:63-70`; `rstsr/Cargo.toml:97-105`; `rstsr/src/prelude.rs` gates | true |
| `ilp64`, `dynamic_loading` forwarded; `cuda-XXXXX` pins (76) | `rstsr/Cargo.toml:71-94, 119-133` | true |
| Fresh device starts at `FlagOrder::default()`; feature rule; both on is an error (82) | `rstsr-common/src/flags.rs:57-66`; `rstsr-common/src/lib.rs:28-29`; every device constructor | true (the `compile_error!` is skipped under clippy only) |
| Default order controls creation layout, broadcasting alignment, flattened visit order (87) | `rstsr-core/src/docs/order_semantics.md:30-60`; anchor live on docs.rs 0.10.4 (fetched) | true |
| `same_device` sets: serial order; Faer/BLAS order + threads; CUDA/HIP ordinal Arc, flags as stored, order; stream excluded (93-95) | `device_cpu_serial/device.rs:11-14`, `device_faer/device.rs:48-53`, `blas-traits/device_impl/device.rs:41-46`, `rstsr-cuda/src/device.rs:700-708`; bodies identical at tag `rstsr-v0.11.0-alpha.1` | true |
| Guards report `DeviceMismatch` (100) | `op_binary_common.rs:184`, `op_binary_arithmetic.rs:1586`, `matmul.rs:314`, `assignment.rs:266` | true, correctly scoped |
| `same_device` is not the copy predicate (102) | `rstsr-core/src/tensor/device_conversion.rs:25-40`; no `DeviceChangeAPI` impl reads it | true |
| Host family re-homes buffer, keeps layout; other family copies; `into_device` gathers non-covering layouts (107) | `device_cpu_serial/conversion.rs:13-22`, `device_faer/conversion.rs:188-227`, `blas-traits/device_impl/conversion.rs:41-47`; `into_owned()` first | true (see S8) |
| External links | all 200 by HTTP check except `https://docs.rs/rstsr-hip` (404, correctly avoided) | true |
| Book links and anchors | `numpy-cheatsheet.mdx:645`, `00-installation.mdx`, `02-structure_and_ownership.mdx`, `reference/index.mdx`, `order-issue.mdx` exist | true |

## Listing and evidence assessment

- **Visible outputs**: in-tree listing against `rstsr 0.10.4`:
  `cargo test --offline --locked -p features-default --test device_selection -- --nocapture --test-threads=1`
  with `CARGO_TARGET_DIR=/tmp/phase1-review-target`: 5 passed, stdout
  identical to LS:22-27, 47, 52-54, 59-61, 131-133. Scratch crate against
  the published `0.11.0-alpha.1` (all `rstsr*` resolved to `0.11.0-alpha.1`
  per its `Cargo.lock`): 5 passed, identical stdout.
- **No overclaim**: the listing constructs `DeviceCpuSerial`, `DeviceFaer`
  and one `DeviceOpenBLAS` value only; no GPU device, no GPU execution claim
  in either locale. CUDA and HIP statements are source and README claims.
- **Pointer assertions are sound**: LS:107-109 compares the address before
  and after a move of the same `Vec` (no reallocation can occur); LS:115-118
  keeps `base` alive while `part` exists, so the two live allocations cannot
  share an address.
- **Version tension, decision**: the front matter is right to say
  `0.11.0-alpha.1` (book-wide convention, and the published 0.10.4 facade has
  no `cuda`, `accelerate` or `hip` features at all). The listing lock at
  0.10.4 is the book-wide `>=0.7.9` convention; Cargo will not select a
  pre-release for that requirement, and `book/Cargo.toml` is outside the
  bounded paths. I recommend not changing it in this package: the alpha.1
  run above closes the evidence gap without touching the repository. Record
  that run in NOTES section 6 and the PR body. If the in-repo listings should
  track the alpha, that is a separate book-wide task, because pinning only
  `features-default` would split the listing workspace. This differs from
  Kimi M2's suggested fix only in scope, not in substance.
- **Evidence sufficiency**: sufficient for every CPU claim; sufficient for
  the GPU claims at the "source-checked, not executed" level the package
  requires. The corrections required are S1 to S5, none of which changes a
  tested behavior.
- **Build artifacts**: the existing `book/build` (11:19, after the last
  source edit at 11:17) contains all six explicit anchors and all five
  anchor code blocks in both locales (checked by tag-stripped text). Not
  rebuilt by this review.

## EN/ZH semantic parity

Paragraph-by-paragraph comparison of all 115 lines: headings, anchors, table
rows and their descriptions, bullet order, every link and literal, the info
box, and the listing anchors match. Terminology is consistent (`设备类型`,
`设备值`, `默认顺序`, `feature`, `crate`). No statement is present in one
locale and absent or different in the other; every defect above exists
identically in both, and each fix is given for both. Naturalness of three
phrases is Kimi's m1 and not re-litigated here.

## Bounded scope

Exactly the seven permitted paths are touched; `git diff --check` is clean;
the four navigation edits are one sentence (Installation, EN and ZH) and one
bullet (Reference, EN and ZH) with matching link text to the page titles. The
sidebar and `fundamentals/index.mdx` (`<DocCardList />`) are autogenerated,
so no edit was needed. Front matter matches the sibling pages. No em/en dash,
trailing whitespace, or local/trajectory path in the new files. No runtime,
API, Cargo, or CI change. No Phase 2 conversion subsection is created or
linked.

## Commit verdict

Do not commit as is. Apply S1 to S5 (ten edited lines of prose across both
locales plus the listing reorder), have the delta re-checked, then commit as
the single group commit. S6 and S7 are cheap enough to include in the same
pass; S8 to S11 are notes for the lead or for separate tasks.

---

# Delta re-review (targeted), 2026-12-19

Reviewer: GLM-5.4 (`phase1-device-glm`), read-only. Scope: the writer's
fix pass on the same base `16139361` and the same seven files (navigation
diffs, HEAD, front matter, and `book/Cargo.toml` unchanged, verified). Method:
re-read both locales and the listing, re-check each finding against source,
mechanical EN/ZH literal parity, and independent re-runs of the fixed listing
(scratch target dirs under `/tmp`, removed afterwards).

## Delta verdict

**No Critical, Major, or Medium blocker remains. COMMIT-READY.**

## Findings after the fix pass

| ID | Status | Where | Check |
 --- | --- | --- | --- |
| S1 | fixed | EN:56, ZH:56 | "It implements none of the `rt::linalg` entries ... The Array API `linalg` functions of `rstsr-core`, such as `matmul` and `vecdot`, are available as naive serial implementations." True: 0 `rstsr-linalg-traits` impls for the serial device; `device_cpu_serial/linalg/{matmul,vecdot}.rs` exist. `rstsr-core` has no `rt::linalg` module, so "`rt::linalg` entries" is unambiguous. |
| S2 | fixed | EN:56, EN:113, ZH:113; NOTES section 5 | No sentence names a "device-support section" any more (0 occurrences in either locale); the `eigh` link is presented as the function's API reference. NOTES section 5 now records that both `latest` (0.10.4) and the versioned alpha.1 page show only the signature. |
| S3 | fixed | EN:45, ZH:45 | "`BlasThreadAPI` on the device value (the trait is reachable as `rt::blas`), with the backend-specific scope documented in the `threading` module of the device crate". Matches `rstsr_blas_traits::prelude` (trait) and `rstsr_openblas::threading` (module). |
| S4 | fixed | EN:78, ZH:78 | "requirements of the CPU backends (for example the OpenBLAS library and an OpenMP runtime) ... per-backend detail, including the GPU requirements, lives in the device crate documentation". Installation has the OpenBLAS/OpenMP text; no CUDA claim is left. |
| S5 | fixed | LS:24-29 before :31; LS:48 and :61-65 before :67; LS:135-141 before :143; NOTES section 4 | Every assertion precedes the first `println!` of its anchor; initial `C` asserted (`assert_eq!(initial_order, FlagOrder::C)`, LS:48); BLAS stride asserted (LS:136); the two assert-only anchors are unchanged. NOTES section 4 now matches the code. |
| S6 | fixed | EN:43, ZH:43 | `rt::cuda::DeviceCuda::new(ordinal)`, `rt::cuda::device_f`, `rt::hip::DeviceHip`. |
| S7 | fixed | EN:40, ZH:40 | "It takes no thread count; its default order is its only setting." |
| S8 | fixed | EN:107, ZH:107 | "the implemented host CPU device pairs (serial, Faer, and the enabled CPU BLAS device, each with itself and with the others)": exactly the six `DeviceChangeAPI` pairs that exist. |
| S9 | recorded, no page change | NOTES section 7 | Release caveat carried as written. |
| S10 | left untouched, as recommended | NOTES section 8 item 1 | Separate task on `order-issue.mdx:46`. |
| S11 | fixed | EN:66, ZH:66 | "not callable on the device, or ... refused at run time with a named error; it never falls back": compile-time absence versus named runtime refusal, stated correctly. |

Kimi's m1 and m2 are also applied (ZH:54, ZH:95, ZH:100; EN:57/ZH:57
"some call forms have no implementation on it"); meanings are preserved.

## Regression checks

- **Listing, in-tree (`rstsr 0.10.4`)**: `cargo test --offline --locked -p
  features-default --test device_selection -- --nocapture --test-threads=1`
  with `CARGO_TARGET_DIR=/tmp/phase1-delta-target`: 5 passed, stdout
  identical to LS:32-38, 68, 70-72, 74-76, 144-146.
- **Listing, published `0.11.0-alpha.1`** (scratch crate, `rstsr`,
  `rstsr-core`, `rstsr-openblas` all resolved to `0.11.0-alpha.1`): 5
  passed, identical stdout. Confirms the writer's post-fix run.
- **EN/ZH parity**: 0 per-line differences in code spans, links, explicit
  anchors, and listing fences across all 115 lines; 10 table rows each.
- **Hygiene**: `git diff --check` clean; no em/en dash, trailing
  whitespace, or local/trajectory path in the three new files.
  `rustfmt --check` (root `rustfmt.toml`) passes for
  `device_selection.rs`; the two files it reports in the same package
  (`tensor_creation.rs`, `tensor_rust_conversion.rs`) are pre-existing and
  untouched.
- **Build artifacts** (`book/build`, 11:47, after the last source edit at
  11:44): both locales contain the corrected prose (`rt::cuda::DeviceCuda`,
  `rt::hip::DeviceHip`, `BlasThreadAPI`) and the reordered listing; the old
  "not a linear-algebra device", "device-support section", and "or a CUDA
  toolkit" strings are gone; five Rust blocks in each.
- **Scope**: still exactly the seven bounded paths.

## Residual notes, none blocking

- N1. EN:56/ZH:56 names `matmul` and `vecdot` without a path; they are
  `rt::matmul` and `rt::vecdot` at the `rt` root. The book spells them bare
  elsewhere, so this is consistent; optional to add the paths.
- N2. EN:113/ZH:113 "The API documentation of a function states which
  devices implement it" is the book-wide convention statement (same as EN:10
  and EN:66) and is true at HEAD; today's published `eigh` page still shows
  the signature only. Acceptable now that nothing is attributed to a named
  section; the `#device-support` anchor can return after the release.
- N3. EN:78/ZH:78: Installation has a per-feature section only for
  `rstsr-openblas`; the other five CPU BLAS backends appear there by feature
  name. The sentence's example is OpenBLAS and its second clause routes
  per-backend detail to the crate docs, so it holds as written.
- S9 (publish only with a release that contains `hip`, `rstsr-hip`, and the
  exemplar docs) and S10 (`order-issue.mdx:46`) remain lead-level
  follow-ups, recorded in NOTES sections 7 and 8.

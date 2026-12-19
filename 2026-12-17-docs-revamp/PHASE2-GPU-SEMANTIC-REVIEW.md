# PHASE2-GPU-SEMANTIC-REVIEW

Independent semantic review of the GPU Phase 2 package (2E streams/events/pinned
memory, 2F GEMM/linalg compute policy).

- Reviewer: `phase2-gpu-glm` (GLM-5.4 independent semantic review), 2026-12-19,
  roughly 17:20-18:00 (+08:00).
- Target: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, base
  `527386d5` plus the 13 uncommitted files (6 modified, 7 untracked), all under
  `book/`.
- Mode: read-only on tracked files. No commit, fetch, worktree, or nested
  writer. The evidence runs wrote only git-ignored build output
  (`book/listings/gpu-current/target`, `book/target`, `book/build`,
  `book/node_modules/.cache`); `git status --short -uall` shows the same 13
  paths before and after.
- Inputs read in full: `PHASE2-TEACHING-GAPS.md`, `ROADMAP.md` 2E/2F and the
  package rules, `PHASE2-GPU-NOTES.md`, the four nested reports
  (`PHASE2-GPU-SCOUT-2E/2F.md`, `PHASE2-GPU-LISTING-2E/2F.md`), the complete
  diff of the 6 tracked files, the 4 new pages in both locales, both listing
  files, the listing `Cargo.toml`, and the cited CUDA/HIP source.

Path abbreviations: `EN12` = `book/docs/fundamentals/12-gpu_streams_events_and_pinned_memory.mdx`,
`EN13` = `book/docs/fundamentals/13-gpu_compute_policy_for_gemm_and_linalg.mdx`,
`ZH12`/`ZH13` = their `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/`
mirrors, `L2E` = `book/listings/gpu-current/tests/gpu_streams_events.rs`, `L2F` =
`book/listings/gpu-current/tests/gpu_compute_policy.rs`, `C` =
`crates-device/rstsr-cuda/src`. A page line number without a locale prefix is
the same line in the EN and ZH file (the four pages are line-aligned).

## 1. Verdict

**Commit after one small book-only fix round. No Critical finding.**

- Every runtime statement I could execute was re-executed on this host (MSI,
  two RX 9070, HIP) and holds: `gpu_streams_events` 11 passed, `gpu_compute_policy`
  10 passed, all 21 tests, `--test-threads=1`. Every one of the 91 `// output:`
  lines and the 4 stderr trace lines equals the executed output byte for byte.
- Every claim about streams, default/explicit streams, `same_device`, events,
  sync scopes, lifetime, pinned allocation/transfer/host views, transfer
  blocking, the policy vocabulary, arithmetic vs procedure semantics,
  output-keyed fallback, per-call replacement, exhaustion, each of the five
  policies, workspace, verification, and the capability report was checked
  against the current source and the device-crate tests, and is correct except
  for the findings below.
- **No CUDA runtime claim is made.** The info boxes say CUDA was compiled but
  not executed, the NVIDIA host is offline (`tailscale status`: `a-revomech`
  offline, last seen 5h ago), and I confirmed both listings build under
  `--features cuda` with `--no-run`. One sentence on page 12 nevertheless states
  a CUDA runtime outcome as fact (Me2); it needs a hedge, not new evidence.
- One Major finding is a factual error in the CUDA/HIP family table on page 13
  (cuTENSOR row), which contradicts the policy table on the same page. Three
  Medium findings are misleading or incomplete contract statements. All are
  one-to-three-sentence edits in EN and ZH. No listing change is needed.
- The `gpu-current` workspace is isolated (own `[workspace]`; the book
  workspace's only member is `features-default`), and the default CPU book
  suite is unchanged: 16 binaries, 123 tests, 0 failures.
- Stale CUDA source comments are logged in section 6 and must not be edited in
  this book commit.

Because the plan is a single commit, fix M1 and Me1-Me3 before committing. Low
items can go in the same round or a follow-up.

Severity key: **Critical** = false or broken content that must not ship;
**Major** = materially misleading contract statement in new content;
**Medium** = imprecise or incomplete statement that can lead a reader to a
wrong action, or an unqualified runtime claim; **Low** = wording, precision, or
hygiene.

## 2. Findings

### Major

**M1. Page 13:174 (EN13, ZH13): the CUDA column says cuTENSOR takes "all five
policies, gated by capability"; `Performant` never fits on cuTENSOR, on any
hardware.**

- Source: `C/einsum/flags.rs:129-131` returns `CutensorAsk::No(PERFORMANT_WHY)`
  for `Performant` before the HIP arm, so it applies to CUDA too. Tests:
  `performant_never_fits` (`C/einsum/flags.rs:284-296`, every output type) and
  `cutensor_performant_never_fits` (`C/device.rs:1077-1082`, on a synthetic
  "capable" report).
- The page already states the correct fact in its policy table at 13:109
  ("cuTENSOR offers none, so it never fits"), so the page contradicts itself.
  This table is the CUDA-versus-HIP summary the roadmap 2F asks for, so the
  error is in the deliverable's key place.
- Fix (both locales), row `cuTENSOR / hipTensor`, CUDA cell: "`Effective`,
  `Pedantic`, `Reduced`, and `Emulated`, gated by capability; `Performant`
  never fits". ZH: "`Effective`、`Pedantic`、`Reduced` 与 `Emulated`，受能力门槛限制；`Performant` 永不契合".

### Medium

**Me1. Page 13:92 (EN13, ZH13): `out::<TC>()` is described as needed only
"when the output storage type differs from the natural one"; it is always
required to run the product.**

- Source: `MatMulWithPolicy::out<TC>` has no default type parameter
  (`C/matmul/tensor.rs:343-362`); nothing is enqueued until `out`/`out_f` is
  called, and dropping the builder does nothing. The listing `L2F:272` and
  `L2F:279` correctly write `.out::<f32>()` for an `f32 x f32 -> f32` product,
  which the prose does not explain.
- Fix (both locales): "The allocating entries return a `MatMulWithPolicy` value
  that does nothing until you complete it with `out::<TC>()` (or `out_f`),
  naming the output storage type; that is how a mixed-storage product such as
  `f16 @ f16 -> f32` names its output." ZH: "带分配的入口返回一个 `MatMulWithPolicy` 值，在您用 `out::<TC>()` (或 `out_f`) 指明输出存储类型并完成它之前什么都不会执行；混合存储的乘积 (例如 `f16 @ f16 -> f32`) 正是这样指定输出类型的。"

**Me2. Page 12:186 (EN12, ZH12): a CUDA runtime outcome is stated as fact
without a CUDA run, and it is only half right by source reading.**

- Text: "CUDA has no such pre-check in RSTSR; a cross-ordinal use surfaces as a
  driver error mapped to `DeviceError`."
- The HIP half is tested (`rstsr-hip/tests/entry_develop/test_multi_device.rs:223-237`).
  The CUDA half was never run (NVIDIA offline), and the 2E scout marks it
  "INFERRED, untested" (`PHASE2-GPU-SCOUT-2E.md` §4.3, §6.14). By source,
  cudarc's `CudaEvent::record` does check the context and returns
  `CUDA_ERROR_INVALID_CONTEXT` (cudarc 0.19.10 `driver/safe/core.rs:587-590`,
  mapped to `DeviceError` by `C/error.rs:9-19`), but `CudaStream::wait` has no
  check and calls the driver directly (`core.rs:821-830`), so for `wait` the
  outcome is driver-defined, not a guaranteed `DeviceError`.
- This breaks the page's own evidence statement and the roadmap 2E rule
  ("Runtime statements require evidence on the named backend").
- Fix (both locales): "CUDA has no such pre-check in RSTSR and passes the
  request to the driver; by the binding's source, `record` on a stream of
  another context is rejected before the driver call, and `wait` is left to
  the driver. This CUDA path was not executed for this page. Neither backend
  makes cross-ordinal events a supported pattern."

**Me3. Page 13:184 (EN13, ZH13): the `eig` bullet says hipSOLVER "leaves the
mutable input intact" and omits that the input is still scratch.**

- Source: `C/linalg/hip-doc.md:17-18` ("hipSOLVER leaves a mutable input
  intact, so callers must still treat it as scratch") and
  `crates-device/rstsr-hip/support.md` (the `eig` section: "the input is still
  scratch and must be treated as destroyed").
- As written, the bullet invites the reader to keep using `A` after `eig`,
  which the support statement disclaims.
- Fix (both locales): append "; the input is still scratch and must be treated
  as destroyed". ZH: "；该输入仍是草稿空间，必须视为已被销毁".

### Low

**L1. Info box, 12:16 and 13:16 (all four files): "The exact commands and
results are recorded in the notes of the documentation campaign."** A reader
cannot reach those notes, and "runs against the working-tree sources" has no
meaning outside the repository. Fix: name the version and the commands, for
example "The listings run against `rstsr` 0.11.0-alpha.1 from the independent
`book/listings/gpu-current` workspace: `cargo test --features hip --test
<stem> -- --test-threads=1`, and `CUDARC_CUDA_VERSION=12060 cargo test
--features cuda --test <stem> --no-run` for the compile-only CUDA check."

**L2. 13:16 (EN13, ZH13): "The one listing whose behavior is HIP-specific says
so."** Two listings are HIP-only (`policy_ordered_fallback_hip_01`,
`policy_exhaustion_hip_01`); 13:73 correctly says "the next two listings".
Fix: "Listings whose behavior is HIP-specific say so." (ZH12:16 already uses
the plural form.)

**L3. Listing headers `L2E:2` and `L2F:2`: "Build with `--features hip` (run on
this host) or `--features cuda` (compile only)."** This is session state in
tracked code and tells a future NVIDIA reader that CUDA is compile-only. Fix:
"Build with `--features hip` or `--features cuda`; run with
`-- --test-threads=1`."

**L4. 12:112 (EN12, ZH12): "scalar upload and download | the call
synchronizes".** True for the user-facing scalar paths (`get_index`,
`set_index`, `to_scalar` go through `d2h_scalar`/`h2d_scalar`, which
synchronize, `C/transfer.rs:34-69`), but the crate-internal
`upload_scalar`/`download_scalar` are asynchronous (`C/transfer.rs:71-91`).
Fix: "single-element host reads and writes (`get_index`, `set_index`,
`to_scalar`)".

**L5. 13:171 (EN13, ZH13): the HIP GEMM row lists `Pedantic` as accepted, but
on the classic route it is still gated on the `hipblasSetMathMode` symbol
(`math_only`, `C/cublas_wrap/gate.rs:117-122`, `:143`).** Fix: add to the HIP
column header or a note under the table: "HIP acceptance is also subject to
the loaded libraries".

**L6. 13:158 (EN13, ZH13): "the verdict of each attempt".** One
`MatMulResolution` carries one verdict (`C/compute_mode.rs:779-780`;
`C/device.rs:244-248`); per-attempt lines exist only as the `trace_matmul`
stderr output or inside the exhaustion message. The listing
(`policy_trace_01`) also uses `resolve_matmul_shapes_f` and `trace_line`,
which the prose never names. Fix: "the workspace the route would want, and the
verdict of the selected attempt or the exhaustion message naming every
attempt. `MatMulResolution::trace_line(m, k, n, batch)` formats that as the
line the trace flag prints."

**L7. `L2E:375` comment: the printed stride `[1, 4]` holds for the row-major
default order** (writer open item 6; `tensor_f` lays out by `default_order()`,
`C/pinned/device.rs:126-129`). Fix: "(row-major default order)".

**L8. Observation, no fix required: `event_orders_work_01` (`L2E:163-192`)
demonstrates the event API but cannot show that the event is what makes the
result correct**, because same-ordinal `to_device` is a relabel and `rt::add`
orders a foreign-stream input itself (`C/kernel.rs:1177-1228`). Optional
comment: "the result would also be ordered without the event; the explicit
event is for work you enqueue yourself".

**L9. Scope note: roadmap 2E asks for the page to be "linked from the device
guide and both device crates".** The device guide link is in the diff; the
crate-side links (`rstsr-cuda/src/lib.rs`, the `rstsr-hip` readme) are not,
because crate sources are out of this package's scope. Follow-up.

## 3. What was verified, topic by topic

Every item below was checked against the current source at `527386d5`
(unchanged by the diff); HIP items were also executed.

### 2E: streams, events, pinned memory (page 12)

| Claim (page line) | Source / evidence | Result |
| --- | --- | --- |
| Three execution rules (31-33) | `C/lib.rs:20-23`; cudarc `CudaSlice::drop` is stream-ordered, or sync-then-free without the async pool (`cudarc-0.19.10/src/driver/safe/core.rs:855-875`) | correct |
| Device value carries the stream; cloning shares it (35) | `C/device.rs:38-43` | correct |
| One registry-canonical context and default stream per ordinal, non-blocking, not the legacy null stream (39) | `C/registry.rs:21-26`, `:47-53`; cudarc `new_stream` uses `StreamKind::NonBlocking` (`core.rs:726-738`) | correct |
| `new_stream()` keeps flags/order; `new_stream_with_ordinal` starts from defaults; `set_stream_f` refuses another ordinal with `DeviceMismatch` (46) | `C/device.rs:62-87`, `:129-139` | correct |
| Per-stream state (48) | `C/stream.rs:27-56` (cuTENSOR slot is behind `cutensor_bindings`; not claimed otherwise) | correct |
| Stream change does not retag tensors; `to_device` is a relabel (50-55) | `C/device.rs:120-128`; `L2E:132-139` asserts pointer equality | correct |
| `same_device` compares ordinal object, flags as stored, default order; not the stream (59-65) | `C/device.rs:700-708`; `test_device_basic.rs:58-79`; `L2E:93-96` | correct |
| Ops order foreign-stream inputs and outputs (70) | `C/kernel.rs:1177-1228` | correct |
| Second ordinal: separate context, default stream, pinned endpoint (72) | `C/registry.rs:166-174`; `C/pinned/device.rs:152-155`; `L2E:532-542` | correct |
| Two-device listing returns early (77) | `L2E:509-513` | correct |
| `record` captures prior work only; `wait` does not block the host; `synchronize` blocks; `is_complete` polls; unrecorded event is complete (86) | `C/event.rs:12-19`, `:96-106` | correct |
| Timing disabled, no elapsed-time API (88) | `C/event.rs:18-19`, `:35` | correct |
| Sync table (94-99) | `C/sync.rs:21-59`; `C/device.rs:495-505` | correct |
| Free sync functions reachable as `rt::cuda::*` / `rt::hip::*` (104) | `C/prelude.rs:84-94`; `rstsr/src/prelude.rs:126-129`, `:161-164` | correct |
| Transfer table (110-116) | `C/transfer.rs:34-130` (pageable and user-facing scalar paths synchronize), `C/pinned/conversion.rs:26-112` (consuming pinned form drops the source, whose `Drop` syncs: `C/pinned/buffer.rs:243-251`), `C/pinned/transfer.rs:12-57` | correct; see L4 |
| `h2d_pinned_async`/`d2h_pinned_async` not in the facade prelude (123) | `C/prelude.rs:84-94`; `rstsr/src/cuda.rs:11` | correct |
| `DeviceCudaPinned` owns no stream, no operation traits (127) | `C/pinned/device.rs:13-28` | correct |
| Initialized vs `unsafe` uninitialized allocation (134) | `C/pinned/device.rs:61-118`; `C/pinned/buffer.rs:50-71` | correct |
| One event per buffer; copy waits, enqueues, records; accessors sync first (135) | `C/pinned/mod.rs:13-16`; `C/pinned/buffer.rs:156-206` | correct |
| Drop syncs then frees; consuming forms block; immediate destination drop is safe (136) | `C/pinned/buffer.rs:243-251`; `test_pinned.rs:203` | correct |
| Sequential cross-stream use safe, simultaneous use undetected (138) | `C/pinned/buffer.rs:33-39` | correct |
| `WRITE_COMBINED` semantics; no device pointer from pinned pages; `PORTABLE`/`MAPPED` constants only (145) | `C/pinned/buffer.rs:18-26`; grep finds no host-to-device pointer path | correct |
| `host_view[_mut]` return `TensorView`/`TensorMut` (alias of `TensorViewMut`) on `DeviceCpuSerial`, layout preserved, `*_on` on any `Vec<T>` device, sync first, borrow rules (154-156) | `C/pinned/view.rs:8-94`; `rstsr-core/src/tensorbase.rs:56-63` | correct |
| Device-crate tests use an event between producer and consumer (165) | `test_pinned.rs:245-263`, `:283` | correct |
| Spelling table (171-180) | `C/prelude.rs:49`, `:68-81`; `rstsr-hip/src/lib.rs:81` | correct |
| Backend-specific list (186-189): HIP event pre-check, peer-copy paths, flag encoding, everything else shared | `C/event.rs:57-81`, `:115-124`; `C/transfer.rs:142-151`, `:167-211` (HIP), `:221-274` (CUDA); `rstsr-hip/src` symlinks | correct except the CUDA half of 186 (Me2) |
| No promise of stream/device drop safety; no "everything is async" (196-198) | conservative; consistent with `C/lib.rs:20-23` | correct |

### 2F: compute policy (page 13)

| Claim (page line) | Source / evidence | Result |
| --- | --- | --- |
| Runtime rule, never a cast; keyed by output storage type (22-28) | `C/compute_mode.rs:1-8`, `:897-921` | correct |
| Integer/boolean outputs have no output type, run on the naive kernel, reject rules as configuration errors (40) | `C/compute_mode.rs:41-43`, `:923-932`; tiled covers f32/f64 only (`C/matmul/drivers/tiled.rs:213-221`); `L2F:342-354` | correct |
| Vocabulary: `ComputeMode` and `ComputeRule` are structs (41-45) | `C/compute_mode.rs:421-428`, `:510-516`; `L2F:28-71` | correct |
| Arithmetic vs procedure policies (53-57) | `C/compute_mode.rs:10-22`, `:153-186` | correct |
| Rules live in `compute_fallback`; no dedicated setter (61) | `C/flags.rs:30`; `C/device.rs:141-161` | correct |
| Resolution: exact output key, no real-to-complex inheritance, declared order, built-in `[Effective]` on no match, no implicit append, exhaustion is `UnImplemented` naming every attempt (65-68) | `C/compute_mode.rs:897-934`; `C/matmul/drivers/mod.rs:779-827`; `L2F:98-250` | correct |
| HIP-only decline and exhaustion listings (73-80) | executed; exact strings at `C/matmul/drivers/cublas_lt.rs:314-323`, `cublas_ex.rs:162-175` | correct |
| `geev` keys on the input scalar type (83) | `C/linalg/doc.md:101-108` | correct |
| Per-call replacement, same exhaustion rule, no inheritance, other flags from the device (87-92) | `C/matmul/tensor.rs:7-19`; `C/compute_mode.rs:903-907`; `L2F:255-310` | correct except 92 (Me1) |
| Configuration errors vs capability declines (98) | `C/compute_mode.rs:472-490`, `:923-932`; `L2F:315-361` | correct |
| Policy table (105-113) | `C/compute_mode.rs:116-186`; `C/cublas_wrap/gate.rs:166-209`, `:290-306`; `C/einsum/flags.rs:124-148`; `C/cusolver_wrap/gate.rs:186-214` | correct |
| Capability conditions (fixed-point cc 8.0+, BF16x9 cc 10.0/10.3, version-dependent) (115) | `C/compute_mode.rs:850-877`; `C/cublas_wrap/gate.rs:60-105` | correct |
| `Performant` may be native; `Pedantic` not bitwise; `Emulated` no error bound (119-120) | `C/compute_mode.rs:175-178`, `:389-395` | correct |
| `WorkspacePolicy` shapes, 512 MiB default ceiling, `Fail`/`Shrink` halving, per-stream grow-only, releasable (129) | `C/compute_mode.rs:547-625`; `C/stream.rs:38-41`; `C/device.rs:163-237`; `L2F:409-466` | correct |
| cuSOLVER buffers independent of `WorkspacePolicy::None`; emulated GEMM needs non-zero workspace (131) | `C/device.rs:163-165`; `C/cublas_wrap/gate.rs:443-456` ("0-byte workspace was measured to run native") | correct |
| `verify_compute` mechanics and limits (135-147) | `C/matmul/doc.md:803-821`; `C/cusolver_wrap/gate.rs:252-257`; `C/einsum/flags.rs:214-218`; `L2F:469-508` (`verified: None` with `Effective`) | correct |
| `compute_capabilities()` fields, every combination, `supports` meaning (156) | `C/compute_mode.rs:214-271`; `C/device.rs:519-672`; 192 entries in `L2F:374`, `:405` | correct |
| Shared source; both default `Effective` (165) | `rstsr-hip/src` symlinks; `C/flags.rs:68` | correct |
| HIP column of the family table: GEMM Effective/Pedantic/Performant; BLAS-3 Effective/Pedantic; hipSOLVER Effective; hipTensor Effective/Pedantic (171-174) | `C/matmul/drivers/cublas_lt.rs:314-323`; `cublas_ex.rs:162-175`; `C/cublas_wrap/gate.rs:135-149`, `:290-306`; `C/cusolver_wrap/gate.rs:197-214`; `C/einsum/flags.rs:132-146`; `rstsr-hip/support.md` "Compute policies on HIP" | correct; CUDA cuTENSOR cell wrong (M1); see L5 |
| Refusal mechanism identical; no silent substitution or append (176) | `rstsr-hip/support.md:728-732`; `C/linalg/hip-doc.md:11-16` | correct |
| HIP workspace: classic/GemmEx zero user workspace, hipBLASLt keeps its own (182) | `rstsr-hip/support.md:736-740`; `C/matmul/drivers/cublas.rs:619-623`, `cublas_ex.rs:428-429` | correct |
| Hermitian diagonal canonicalization; `eig` input; non-finite `info` not pinned (183-185) | `rstsr-hip/support.md` eigensolver sections; `C/linalg/hip-doc.md:6-38` | correct except 184 (Me3) |
| Limits list (191-195) | consistent with `C/compute_mode.rs:225-226`, `:394-395` | correct |

### Navigation, links, versions

- All 46 `file=`/`anchor=` references (12 + 11 per locale) resolve to exactly
  one `// ANCHOR:`/`// ANCHOR_END:` pair; the 23 anchor names are unique. The
  remark plugin resolves the stem by walking `listings/`
  (`book/src/remark-code-snippets-anchor.js:20-47`), and the presets config
  applies it to the docs plugin in both locales.
- The three navigation edits are placed as the notes describe
  (`00-installation.mdx:289`, after the HIP support-document link and before
  the info box; `07-device_selection.mdx:115-116`; `reference/index.mdx:47-48`),
  with zh-hans mirrors at the same lines.
- All 23 distinct external URLs return HTTP 200 (docs.rs `latest` serves
  `rstsr-cuda 0.11.0-alpha.1`, the same version as the page front matter and
  the in-tree source; the `TensorCudaMatMulAPI` page matches the in-tree
  signature). Two GitHub links resolve. Limitation, shared with the rest of the
  book: `docs.rs/.../latest/` moves when a new version is published, and the
  GitHub links target `main`, not this branch.
- In the rendered build every internal link on the 10 touched pages (4 new,
  6 modified, both locales) resolves to a built file, the explicit heading ids
  survive, and `device_selection#same-device` exists in both locales.

### EN/ZH semantic parity

`ZH12` and `ZH13` are faithful, section-for-section, anchor-for-anchor
translations of `EN12`/`EN13`: same tables, same caveats, same limits, same
links. Terminology is consistent (锁页, 流, 事件, 可分页, 路径 for route, 能力门槛,
算术策略/过程策略). The ZH pages carry the same defects as EN (M1, Me1-Me3,
L1-L6), so every fix must be applied to both locales.

## 4. Independent checks run (this host: MSI, 2x Radeon RX 9070 gfx1201)

| Check | Command | Result |
| --- | --- | --- |
| 2E HIP runtime | `RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_streams_events -- --nocapture --test-threads=1` | 11 passed, 0 failed, 0.12s |
| 2F HIP runtime | `RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_compute_policy -- --nocapture --test-threads=1` | 10 passed, 0 failed, 0.47s |
| Output blocks | script: every `// output:` line and the 4 `// stderr trace` lines vs captured stdout/stderr | 48 + 43 lines, 0 mismatches; 4 trace lines, 0 mismatches |
| CUDA compile-only | `RUSTUP_TOOLCHAIN=stable CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test <stem> --no-run` | exit 0 for both; the 2 HIP-only tests are absent from the CUDA binary |
| No-feature build | `RUSTUP_TOOLCHAIN=stable cargo test --no-run` | exit 0 |
| CPU book suite | `RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 RUSTFLAGS="-l openblas -l gomp -l lapack" cargo test -- --test-threads=1` (from `book/`) | 16 binaries, 123 tests, 0 failures (per-stem counts equal the non-GPU notes) |
| Workspace isolation | `cargo metadata --no-deps` | book workspace members: `features-default` only; `gpu-current` is its own root |
| Ignored artifacts | `git check-ignore -v` | `gpu-current/Cargo.lock`, `gpu-current/target`, `book/Cargo.lock` ignored by `book/.gitignore:57`, `:62` |
| Bilingual build | `npm run clear && npm run build` | both locales `[SUCCESS]`, 0 warning/error lines; listings rendered (11/10 `// output:` blocks per page), refusal message present |
| Hygiene | nightly `rustfmt --check` (`wrap_comments=false`), `git diff --check`, trailing whitespace, em/en dash, local/trajectory/RUAA paths | all clean |
| Tree unchanged | `git status --short -uall \| wc -l` | 13 before and after all checks |

## 5. Workspace isolation and version limitations

- `book/listings/gpu-current/Cargo.toml` has its own `[workspace]` table;
  `book/Cargo.toml` keeps `members = ["listings/features*"]`, which does not
  match `listings/gpu-current`. The default book build and its suite never see
  a CUDA or HIP dependency (verified by `cargo metadata` and the 123-test run).
- `book/Cargo.lock` resolves `rstsr 0.10.4` from crates.io; the listing lock
  resolves `rstsr`/`rstsr-cuda`/`rstsr-hip 0.11.0-alpha.1` by path with
  `cudarc 0.19.10` and `hiprc 0.2.1`. The page front matter declares
  `0.11.0-alpha.1`. The listings therefore cannot be run from the published
  release; this is inherent to the package design and the page says which
  sources ran.
- The listing build emits 8 pre-existing `dead_code` warnings from
  `rstsr-hip` (`C/backend.rs:15-52` HIP tensor constants, `C/dtype.rs:291-295`),
  visible because `hiptensor` is off. Not caused by this diff; see section 6.

## 6. Stale CUDA source comments (log only; do not edit in this book commit)

- `crates-device/rstsr-cuda/src/stream.rs:24-25`: "Identity is (handle,
  context); the device value's stream participates in `same_device` strictly."
  Contradicted by `crates-device/rstsr-cuda/src/device.rs:29-36` and `:700-708`
  (the stream is not compared) and by `test_device_basic.rs:74-79`,
  `test_kernels.rs:241-256`. The book (page 12 and `07-device_selection.mdx:95`)
  is right to ignore it.
- `crates-device/rstsr-cuda/src/lib.rs:10`: "`stream::CudaStreamObj`:
  user-visible, strictly compared." Same contradiction. `CudaStreamObj`'s own
  `PartialEq` (`stream.rs:369-374`) compares stream identity, not device
  identity.
- Pre-existing, unrelated to this diff, logged because the listing build
  surfaces them: the 8 `dead_code` warnings in section 5.

## 7. Trajectory-only observations (no page impact)

- `PHASE2-GPU-SCOUT-2F.md` §6 says the real HIP files are `lib.rs` and
  `backend.rs`; `rstsr-hip/src/backend.rs` is a symlink to the CUDA file, which
  selects its HIP strings by `cfg(rstsr_hip)`. Only `lib.rs` is real.
- `PHASE2-GPU-LISTING-2F.md` §4 asks to delete a broken `tests/smoke.rs`; it
  is already gone (`book/listings/gpu-current/tests/` holds the two listing
  files only).
- `PHASE2-GPU-NOTES.md` §2 says the 2E listing carries a file-level
  `#![cfg(any(feature = "cuda", feature = "hip"))]`; the 2F listing gates each
  test instead (`L2F:16`, `:96`, ...). Both behave the same (no-feature build
  exits 0), and the notes say so.

## 8. Residual uncertainty

- No CUDA statement in this review is a runtime observation. The CUDA column
  of page 13 and the CUDA half of page 12's backend-specific list are
  source-level readings; only Me2 states a CUDA outcome as if observed.
- The HIP runtime evidence is one host (MSI, gfx1201, ROCm / HIP 7.17 as
  recorded in the notes). The pages scope their host-specific output
  (`cublasLt`, `0 B, none`, `tiled`, the capability strings) as this host's
  observation, and no generalization is made.
- `Pedantic` acceptance on the HIP classic GEMM route depends on the
  `hipblasSetMathMode` symbol (L5); the executed listing only shows the
  Gemm/F32/Effective row of the capability report, so the other HIP rows of
  the family table are source-verified, not executed.

## 9. Delta re-review (round 2, 2026-12-19 17:53-18:01)

Scope: M1, Me1-Me3, L1-L9, the 15-file tree, and immediate regressions only.

### Tree and concurrency

- 15 paths: the 13 of round 1 plus `crates-device/rstsr-cuda/readme.md` and
  `crates-device/rstsr-hip/readme.md` (+11 lines each, a "Book guides" section).
  No device-crate source file changed; the stale-comment files of section 6
  are untouched.
- The tree moved during my first delta pass (17:56:13 listing, 17:56:28 page
  12 EN/ZH, after the writer's 17:54 build). The lead confirmed the declared
  finalizer; I waited, then reviewed a hash-verified settled tree (sha256 of
  all 15 files unchanged across two samples 75 s apart and again at the end).
  The 17:56 changes were the page 12 producer-stream wording (EN and ZH) and
  the page 13 visible fixture narrowing.

### Findings closed (each checked in EN and ZH source and in the rendered build)

| Id | Where | How it was closed | Check |
| --- | --- | --- | --- |
| M1 | 13:178 | CUDA cuTENSOR cell now "`Effective`, `Pedantic`, `Reduced`, and `Emulated`, gated by capability; `Performant` never fits" | matches `C/einsum/flags.rs:129-131`; consistent with 13:109 |
| Me1 | 13:96 | "`MatMulWithPolicy` value that does nothing until you complete it with `out::<TC>()` (or `out_f`), naming the output storage type" | matches `C/matmul/tensor.rs:343-362` |
| Me2 | 12:191 | CUDA half hedged: by the binding's source `record` is rejected before the driver call, `wait` is left to the driver; "This CUDA path was not executed"; neither backend supports cross-ordinal events | matches cudarc `core.rs:587-590`, `:821-830`; the HIP half stays tested |
| Me3 | 13:188 | "; the input is still scratch and must be treated as destroyed" | matches `C/linalg/hip-doc.md:17-18` |
| L1 | 12:16, 13:16 | info boxes name the workspace, `rstsr` 0.11.0-alpha.1, the exact HIP and CUDA commands, the executed test counts (11 + 10 = 21), and state which statements are source-reading | commands equal the ones I ran; counts equal my runs |
| L2 | 13:18 | "Two listings on this page are HIP-only" | matches the two `_hip_01` anchors |
| L3 | `L2E:2`, `L2F:2` | "Build with `--features hip` or `--features cuda`; run with `-- --test-threads=1`." | no session state left |
| L4 | 12:114 | "single-element host reads and writes (`get_index`, `set_index`, `to_scalar`)" | matches `C/transfer.rs:34-69` |
| L5 | 13:180 | "HIP acceptance is also subject to the loaded libraries: for example `Pedantic` on the classic GEMM route needs the `hipblasSetMathMode` symbol" | matches `C/cublas_wrap/symbols.rs:275`, `:387-389` |
| L6 | 13:162 | one `MatMulResolution`, one verdict, per-attempt lines only in `trace_matmul` output or the exhaustion message; `trace_line` and `resolve_matmul_shapes` named | matches `C/device.rs:244-248` |
| L7 | `L2E:378-379` | "(row-major default order)" | matches `C/pinned/device.rs:126-129` |
| L8 | 12:81, 12:88, `L2E:180-181` | the event listing is stated to demonstrate the API, not a case only an event can fix | consistent with `C/kernel.rs:1177-1228` |
| L9 | both device readmes | "Book guides" section linking both pages | URLs equal the rendered routes; forward references until deploy, as the lead stated |

### Unrequested changes checked for regressions

- 13:14, 13:30, 13:39, 13:59, 13:61, 13:128, 13:133, 13:135: rewording of
  the GEMM-only scope, the trace statement, the one-feature listing
  restriction, the `Performant` and procedure-refusal descriptions, and the
  workspace sentences. All match `C/compute_mode.rs:10-22`, `:547-558`,
  `C/cublas_wrap/gate.rs:443-456`. New claim "the `cuda` and `hip` features of
  the facade can be enabled together" (13:39, 12:25): the features have no
  mutual exclusion (`rstsr/Cargo.toml:64`, `:66`) and the notice module
  anticipates a process linking several backends (`C/matmul/notice.rs:6`);
  source-verified, not built by me.
- 12:147, 12:162, 12:174, 12:189, 12:203: `WRITE_COMBINED`, pipeline order,
  shared-source summary, evidence scoping, and the limits bullet. The
  pipeline sentence now records the event on the producer's stream and waits
  on the consuming stream (12:162, both locales), which is correct
  (`C/event.rs:14-15`) and also fixes a ZH sentence that had the recording
  stream wrong.
- 12:164-170: the pipeline listing is now inside a `<details>` element. In
  the rendered build Docusaurus's collapsible theme wraps the summary and the
  full code block (62 token lines) in both locales, and the page continues
  with the next heading, so the code-import ran inside the element.
- `L2F` visible output: `policy_vocabulary_01` no longer prints
  `ComputePolicy::ALL` and `rule for_all`, and
  `policy_exhaustion_hip_01` prints a "message head" and a "first decline"
  instead of the whole exhaustion message. The removed assertions moved
  after `// ANCHOR_END` but stay inside the test, and the printed head and
  decline are slices of the `expected` string that is still asserted
  verbatim against both the resolution verdict and the error tail
  (`L2F:225`, `L2F:235`). Every printed line is still evidence-backed.

### Checks run on the settled tree

| Check | Result |
| --- | --- |
| HIP runtime, both listings, `--test-threads=1` | 11 + 10 passed, 0 failed |
| Output blocks vs executed stdout/stderr | 48 + 42 lines, 0 mismatches; 4 stderr trace lines, 0 mismatches |
| CUDA compile-only, both listings | exit 0 (fingerprint `d8a2cd05ac7b1e29` unchanged); no-feature build exit 0 |
| CPU book suite | 16 binaries, 123 passed, 0 failed |
| Bilingual build | exit 0, 0 warning/error lines; 0 unresolved listing references |
| Internal links, 10 touched pages | 0 missing |
| Anchors | 46 references, 0 broken; identical in EN and ZH |
| Static | nightly `rustfmt --check` clean; `git diff --check` clean; no trailing whitespace, no new em/en dash (the 5 in `rstsr-hip/readme.md` are pre-existing), no local or trajectory path |
| Tree | 15 status entries before and after; sha256 of all 15 files stable |

### Verdict (round 2)

**No Critical, Major, or Medium blocker. Commit.**

All Major and Medium findings and all nine Low findings are closed in both
locales, the two device readmes add navigation only, and no gate regressed.

Residual, optional, none a blocker or a regression:

- 13:30 "you can read every attempt of a call through the trace flags" (and
  the pre-existing 13:151 "traces every attempt"): a rule that does not fit
  the dtype triple prints no trace line and appears only in the exhaustion
  message (`C/matmul/doc.md:825-828`). "every route attempt" would be exact.
- 12:162 describes the event recipe (record on the producer, wait on the
  consumer) and the listing under it uses no explicit event; it relies on the
  automatic ordering the same paragraph mentions. A reader is told this in
  the preceding section (12:88), so no change is required.
- The readme links are English-page URLs and are forward references until
  the site is deployed (lead's statement).

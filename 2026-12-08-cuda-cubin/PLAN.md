# Plan — CUBIN alongside NVRTC in `rstsr-cuda`

Agent-authored 2026-12-08 after the grill closed
([`DECISIONS.md`](DECISIONS.md), D1–D10). This is a handoff for the
implementing session, which already owns the #189 work; **no code was edited
by the grill session**. The plan is deliberately implementation-shaped, not a
second decision record.

## Baseline and constraints

- Target tree: `rstsr/crates-device/rstsr-cuda` at the implementing session's
  branch. The grill observed `rstsr` `main` @ `0d460d3a`; the issue was
  originally reported against `9be5c755`. Re-read the current `kernel.rs`
  before applying anything here; line numbers and neighboring code may have
  moved.
- Reference APIs: `cudarc` 0.19.10 at `~/Git-Others/cudarc`
  (`nvrtc/sys`: `nvrtcGetCUBIN`, `nvrtcGetCUBINSize`,
  `nvrtcGetSupportedArchs`; `nvrtc/result`: `create_program`,
  `compile_program`, `get_program_log`, `destroy_program`; driver safe:
  `Ptx::from_binary`, `PtxKind::Binary`).
- Constraints from D4/D8: no cudarc upstream PR or patch; no `nvcc`/`ptxas`
  subprocess; no `book/` update; no readme user-guide; no cache-write
  warning, auto-prune, PCH, or extra CuPy knobs; no trajectory paths in
  tracked code.
- Branching/commits follow the workspace rules: new branch
  `YYMMDD/<slug>` (suggest `261208/cuda-cubin`), English code/comments/docs,
  no automatic commit in `rstsr` without the owner's word, PR only with
  permission.
- The CUBIN default and the capability change are **two commits**: (1) the
  selector/compile/load/cache capability (default still PTX if that keeps the
  first commit reviewable), (2) the one-line/behavioral default flip to
  `auto = native CUBIN`. The second must be independently revertible.

## B0 — Re-check the current seams (read-only)

1. Re-read `kernel.rs`: `arch_override`, `arch_string`, `KernelKey`,
   `disk_hash`, `kernel_function`, `load_or_compile_ptx`, `cache_dir`,
   `FORMAT_VERSION`, the unit tests that currently reject `sm_80`.
2. Confirm `cudarc` still exposes the sys/result functions above; confirm
   `Ptx::from_binary`/`PtxKind::Binary` still reach `cuModuleLoadData`.
3. Confirm the NVRTC version call (`nvrtcVersion`) and the shape of
   `nvrtcGetSupportedArchs` results; do not assume a hardcoded table.
4. Confirm the current cache path and `FORMAT_VERSION`; capture a baseline
   cold/warm timing and cache size on the available GPU (sm_120 / CUDA 13.2)
   for the later report.
5. Check for a dirty tree or another session's edits. Do not overwrite the
   other session's work; coordinate before touching `kernel.rs`.

## B1 — Selector and image types (pure, testable first)

- Add a typed `ArchRequest` (or equivalent) for
  `auto | cubin | ptx | sm_XY | compute_XY`; parse empty/whitespace as
  `auto`, warn once on anything else and fall back to `auto` (D3).
- Resolve to `ArchChoice { target: String, artifact: Artifact }`:
  `auto`/`cubin` → `sm_<device>`/CUBIN, `ptx` → `compute_<device>`/PTX,
  explicit `sm_XY` → CUBIN, explicit `compute_XY` → PTX. Keep `sm_`/`compute_`
  hostability predicates:
  - `compute_XY` hostable iff `XY <= device`;
  - `sm_XY` hostable iff same major and device minor >= `Y`.
- Add `KernelImage { Ptx(String), Cubin(Vec<u8>) }` (or equivalent) so the
  loader and cache are artifact-agnostic. The resolved target (not the raw
  alias) is the cache-key component (D5).
- Unit tests: every value, empty/whitespace, uppercase, malformed digits,
  unknown word; alias ↔ explicit key sharing; hostable/non-hostable
  predicates; mixed-arch caveat; `ptx` is not presented as the #189 fix.

## B2 — Private CUBIN compile module

- New private module (suggest `src/kernel/compile.rs` or
  `src/kernel/cubin.rs`), `pub(crate)` only. Safe entry point:
  `compile_cubin(source: &str, arch: &str, options: &[String]) -> Result<Vec<u8>>`
  (signature may follow the existing compile options).
- Use `cudarc::nvrtc::result` for create/compile/log/destroy and `sys` only
  for `nvrtcGetCUBIN`/`nvrtcGetCUBINSize`; one RAII guard; `CString` for
  source/arch/options; check the compile status and capture the program log
  on failure; check CUBIN size > 0; return a typed error carrying the log.
- Keep `unsafe` confined to this module; `kernel.rs` sees only the safe
  function. Add a unit test for the error path if it can run without a GPU;
  the happy path needs an NVRTC-enabled integration test.
- Error/API text: include `RSTSR_CUDA_ARCH`, the resolved target, and the
  hint "use `cubin`/unset; `ptx` re-enables the driver-JIT gate" for
  `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

## B3 — Loader and cache integration

- `kernel_function` / `load_or_compile_ptx`: keep the in-memory cache first;
  on a miss, look up the disk artifact (`.ptx` or `.cubin`), else compile and
  write it. Load via `Ptx::from_src` for PTX and `Ptx::from_binary` for
  CUBIN; the rest of the module/function flow is unchanged.
- `KernelKey.arch` is the resolved target; `disk_hash` adds `FORMAT_VERSION`
  5 and the NVRTC version (D5). Do not add the driver version.
- Cache writes: keep the existing best-effort/atomic behavior; extension is
  `.cubin` for CUBIN, `.ptx` for PTX. Old files are not deleted. Optionally
  validate CUBIN length/ELF magic on read and recompile on corruption.
- `RSTSR_CUDA_LOG=1`: one stderr line at first kernel per ordinal; no logging
  crate; include device ordinal/name, compute capability, raw env, resolved
  target, artifact, cache path, NVRTC version (D8). Do not log per kernel.
- Keep `RSTSR_CUDA_CACHE=off`, `RSTSR_CUDA_CACHE_DIR`, `STRICT_FP`,
  `INCLUDE` semantics; no new cache knobs.

## B4 — Arch fallback and warnings

- `auto`: exact native arch if NVRTC supports it; otherwise cap to the
  highest `nvrtcGetSupportedArchs` entry and use PTX with a warning (D6).
  If neither CUBIN nor the capped PTX can load, return an error naming both
  constraints.
- Explicit `cubin`: fail if NVRTC cannot target the device.
- Explicit `sm_XY`/`compute_XY`: compile even when not hostable; warn
  "compiled for X, not loadable on this device (cross-compile?)"; `sm_`
  cross-major is never loadable; `compute_` is forward-compatible only
  down-target.
- Mixed-arch process: aliases resolve per ordinal; explicit targets are
  global; document that a fixed target across a mixed-major process can fail
  on one ordinal.

## B5 — Docs, ADR, and the arch matrix

- Write `rstsr-agents/adr/adr-0015-cuda-nvrtc-cubin.md` (next free number;
  confirm before creating). Record D1–D9 as the canonical rationale:
  compatibility, not load latency; CUBIN default; selector; cache; arch
  policy; alpha rollout. Do **not** update `book/` (stale, out of scope) and
  do not add a readme guide (D8).
- Correct the `lib.rs` environment comment as code-adjacent documentation:
  it currently describes `compute_` PTX only. Point to the ADR; no full guide.
- `scripts/arch-matrix.sh` explicitly sets `compute_$a`, so it remains a PTX
  matrix and its `k_*.ptx` count stays valid; add a short comment only if the
  script's behavior is changed to test CUBIN too. Do not silently change what
  the matrix measures.

## B6 — Tests and evidence

- Unit: selector parsing/resolution, hostability, alias/key sharing, cache
  hash includes NVRTC version, invalid/empty env.
- GPU integration: a trivial NVRTC kernel compiled to CUBIN and loaded;
  `auto` default selects CUBIN; `ptx` selects PTX; invalid env warns;
  `CACHE=off` compiles each process; cache hit does not call NVRTC.
- Full `entry_develop` suite in default-CUBIN and explicit-`ptx` modes on
  the available GPU (sm_120 / CUDA 13.2). Include the #189 paths
  (`rstsr_matmul_mirror`, `rstsr_index_select`) and the reporter's REST
  J/I/K checks.
- Reporter run (preferred, not a hard gate): V100 / driver 550.163.01,
  NVRTC 12.6.3 and 12.8.1, empty cache, full suite; record both modes.
- Record cold/warm timing and cache size (the R1 numbers: PTX cache 589
  files / ~20 MiB; CuPy cache ~9.3 MiB; cold NVRTC ~11.5 ms for the probe;
  load+JIT ~5.4 ms). Do not claim a throughput change; the SASS is the same
  class.
- Commit 1: selector + compile/load/cache, default still PTX if needed for
  review. Commit 2: default `auto = native CUBIN` and the evidence/report.
  No PR without the owner's word; no push to `origin`.

## Acceptance criteria

- #189's `rstsr_matmul_mirror` and `rstsr_index_select` pass on NVRTC
  12.6.3 and 12.8.1 with driver 550.163.01, from an empty cache, in default
  CUBIN mode; no `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- Local full `entry_develop` is green in default-CUBIN and explicit-`ptx`
  modes, with no regression in the existing PTX path.
- `auto` resolves to native `sm_`/CUBIN; `cubin` is explicit native; `ptx`
  is explicit native PTX; `sm_XY`/`compute_XY` keep their NVRTC meanings.
- Empty env is silent `auto`; an invalid env warns once and falls back; no
  panic.
- Cache: new format keyed by source + resolved target + options + NVRTC
  version; `auto`/`cubin` share; `ptx`/`compute_<device>` share; old `.ptx`
  entries are not deleted.
- ADR-0015 is the only documentation deliverable; `book/` is untouched;
  no cudarc change.
- The default flip is a separate, revertible commit.

## Risks / unknowns

- `nvrtcGetSupportedArchs` result shape and the exact NVRTC "max" for the
  installed toolkit; confirm rather than copy CuPy's table.
- CUBIN size/`nvrtcGetCUBIN` behavior when the target is virtual (`compute_`)
  → must be an actual `sm_`; explicit `compute_` is PTX-only.
- `Ptx::from_binary`/`PtxKind::Binary` behavior with the driver's module
  loading; already exercised by the reporter, but re-check on sm_120/CUDA 13.2.
- Cold-compile cost of CUBIN (NVRTC + ptxas) versus PTX; one-time per cache
  key, but the arch matrix and CI may notice. Do not hide it; report it.
- Concurrent cold compiles may duplicate ptxas work; accepted (D9), not a
  correctness issue.
- An NVRTC version bump invalidates the cache via the new key; expected, but
  report the one-time recompile.
- The other session may be editing `kernel.rs`; coordinate before patching.
  This plan is not permission to overwrite uncommitted work.

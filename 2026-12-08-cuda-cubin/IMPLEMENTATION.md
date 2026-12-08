# Implementation and review record — CUBIN default

Status: implemented on `rstsr` branch `261208/cuda-cubin`; review fixes are in
`166b04d2` and `eac48a30`. This file records the implementation outcome and the
evidence that does not belong in tracked code or commit messages.

## Commits

| Commit | Contents |
|---|---|
| `163e5f1a` | capability: NVRTC CUBIN emission, `RSTSR_CUDA_ARCH` selector, `FORMAT_VERSION` 5 + NVRTC-version cache key, ADR-0015 |
| `6b45d72b` | default flip: `auto` resolves to native `sm_` CUBIN; lib docs and ADR |
| `166b04d2` | review fixes: NVRTC ownership move, pure resolver + cache-key tests, D6 both-limits error, #189 regression test, doc/ADR/parity fixes |
| `eac48a30` | remaining review points: enum `KernelArch` in the key/target, raw env in the load error (tested), shared arch checks, `arch_override` simplification, `into_module_image`, concurrency docs |

## Review outcome

Two-axis review (Standards and Spec) against `ef6420c4...6b45d72b` produced 15
points: one Must (the missing `tests/issues/` regression test), six Should, the
rest Could/Defer. Per the owner's direction the Must and Should points and the
ADR/book parity point were fixed in `166b04d2`; history was kept and the fixes
were added as one commit rather than folded into the earlier two.

Applied:

- Moved `nvrtcVersion` and the supported-arch queries into `kernel::compile`,
  so no new `unsafe` remains outside the module that owns raw NVRTC (D4).
- Extracted a pure `resolve_arch` and split `disk_hash_with`; tests cover
  `auto`≡`cubin`, `ptx`≡`compute_<device>`, and NVRTC-version participation
  (D3/D5).
- The `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` message now names both the NVRTC
  cap and the driver's PTX-ISA limit when `auto` capped, instead of advising a
  dead-end `cubin`/unset choice (D6).
- Added `tests/tests_issues.rs` + `tests/issues/issue_189.rs`: both issue
  kernels run against the CPU, and a fresh cache must hold `.cubin` artifacts
  and no `.ptx` (regression mandate).
- Corrected the `auto` fallback and `RSTSR_CUDA_LOG=true` docs; trimmed the
  ADR Decision work log; added the ADR-0015 `book/dev/adr` symlink and the
  ADR↔book parity rule in `rstsr-agents/AGENTS.md`.

The remaining Could/Defer code points were closed in `eac48a30`:

- `KernelKey.arch` and the per-ordinal `arch_slot` now carry `KernelArch`; the
  cache extension, log artifact and CUBIN/PTX compile branch read the enum
  instead of re-parsing the `sm_` prefix, and the enum owns its `Display`.
- The load error quotes the raw `RSTSR_CUDA_ARCH` value (or `<unset>`) and the
  capped/explicit branches are covered by a pure message test.
- `non_empty`/`arch_bounds` replace the duplicated supported-arch checks in
  `auto_target`/`cubin_target`.
- `arch_override` returns `ArchRequest` directly (its `Option` was the
  unset state, which was already `Auto`).
- `KernelImage::into_ptx` is now `into_module_image`.
- The lib docs and ADR record that cold compiles are not locked; concurrent
  threads or ranks may compile the same key twice and the atomic rename keeps
  the cache correct.

The only item not changed is the placement of commit 2's capability hunks
(#13): folding them into commit 1 would rewrite history, which the owner
declined.

## Environment

- RTX 5070 Laptop, `sm_120`; CUDA 13.2 (`V13.2.78`); driver `595.99.02`.
- Linux, workspace nightly toolchain; tests run with `RSTSR_DEV=1` and
  `--test-threads=1`.
- The reporter's failing stack (V100 `sm_70`, driver `550.163.01`) is not
  available here. Per D7 that run is preferred evidence, not a hard gate; it
  remains unverified locally.

## Test evidence

| Command | Result |
|---|---|
| `cargo test -p rstsr-cuda --lib` | 188 passed (185 before the three new tests) |
| `cargo test -p rstsr-cuda --test entry_develop -- --test-threads=1` (default CUBIN) | 230 passed |
| same with `RSTSR_CUDA_ARCH=ptx` | 230 passed |
| `cargo test -p rstsr-cuda --test tests_issues` | 1 passed (`issue_189_default_kernels_are_cubin`) |
| `cargo test -p rstsr-cuda --doc` | 14 passed |
| `cargo test -p rstsr-cuda --all-targets --no-run` | clean |
| `cargo clippy -p rstsr-cuda --lib --tests -- -D warnings` | clean |
| `cargo fmt -p rstsr-cuda -- --check` | clean |

The #189 regression test was confirmed to take the syrk path (a temporary
`trace_matmul` run printed `cublas (syrk) -> ran`), so it exercises
`rstsr_matmul_mirror` and not only the gather. The test skips without a device,
when `RSTSR_CUDA_ARCH` selects a non-default target, or when `auto` legitimately
falls back to PTX because NVRTC is older than the device. CI compiles the new
target in `--all-targets --no-run` but has no GPU, so it runs only locally.

## Cold/warm numbers and cache size

Full `entry_develop` suite, fresh `RSTSR_CUDA_CACHE_DIR` per mode, wall clock
including `cargo` startup and the test harness:

| Mode | Cold | Warm | Artifacts | Cache |
|---|---|---|---|---|
| CUBIN (default) | 27.09 s | 24.23 s | 344 | 32,891,480 B (31.4 MiB) |
| PTX (`RSTSR_CUDA_ARCH=ptx`) | 27.10 s | 24.18 s | 344 | 15,374,913 B (14.7 MiB) |

The cold/warm delta is about 3 s because the suite's runtime dominates; the
cache holds every kernel the suite touches. CUBIN is about 2.1x PTX on disk at
equal artifact count. These numbers are machine-specific and are not a
reporter-V100 comparison.

## Notes

- The book is stale by decision; only the ADR symlink was added, so the
  published book carries ADR-0015 without touching the user guide.
- `scripts/arch-matrix.sh` still runs the PTX matrix; the default suite now
  exercises native CUBIN.

# Phase 2E listing report: streams, events, and pinned memory

Date: 2026-12-19. Worker: `phase2-gpu-writer/w-2e-listing`. Wrote only this report and `book/listings/gpu-current/tests/gpu_streams_events.rs`; no `.mdx`, crate source, `book/Cargo.toml`, or listing `Cargo.toml` changed; no commit/push/fetch/worktree.

Host: `rocminfo` lists two `gfx1201` "AMD Radeon RX 9070" agents and `rocm-smi --showid` lists GPU[0] and GPU[1], so MSI has **two** visible GPUs (the brief said one). The optional `stream_two_devices_01` was included, executed and passed; it skips when `gpu::device_count() < 2`.

## 1. Commands and results

Run from `book/listings/gpu-current/`.

HIP (executed): `RUSTUP_TOOLCHAIN=stable cargo test --features hip --test gpu_streams_events -- --nocapture --test-threads=1`
```text
test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s
```
All 11 tests ran; no skip line for `two_devices` (ordinal 1 was used).

CUDA (compile-only; NVIDIA host `tailscale-revomech` offline): `RUSTUP_TOOLCHAIN=stable CUDARC_CUDA_VERSION=12060 cargo test --features cuda --test gpu_streams_events --no-run`
```text
Finished `test` profile [unoptimized + debuginfo] target(s) in 0.26s
```
CUDA test fingerprint: `features: ["cuda", "default"]`; no CUDA runtime run or output claimed.

`rustfmt --edition 2021 --config wrap_comments=false` and `--check` are clean; the file is ASCII-only (no em/en dash) and has 12 anchors (`stream_backend_alias` + 11 teaching anchors). **All teaching anchors are backend-neutral** (compiled under cuda and hip, executed under hip); there are no HIP-only or CUDA-only anchors. `require_device!`, the two-device guard, and the trait imports sit outside the anchors.

## 2. Anchors: claims and executed stdout

Stdout below is the executed HIP stdout of each anchor, verbatim; the file's `// output:` comments were checked byte-for-byte against `--nocapture` output.

**`stream_backend_alias`** (source lines 1-10; preamble, not a test): aliases `gpu` to `rt::cuda`/`rt::hip` and `Dev` to `DeviceCuda`/`DeviceHip`; anchors use the shared `Cuda*` spellings through `gpu::`. Backend-neutral. stdout: none.

**`stream_default_and_explicit_01`** (test `default_and_explicit_streams`): two `Dev::new(0)` calls share the per-ordinal non-blocking default stream (not the driver legacy null stream); `new_stream()` is distinct; `with_stream` attaches that exact `Arc`; both report ordinal 0; `same_device` holds across streams. Backend-neutral.
```text
ordinal: 0
default stream shared by new(0): true
explicit stream distinct from default: true
with_stream attached the explicit stream: true
streams report the same ordinal: true
same_device across streams: true
```

**`stream_same_device_01`** (test `same_device_ignores_stream`): `same_device` ignores the stream and compares default order (ColMajor differs) and flags as stored (`None` vs `Some(CudaRuntimeFlags::default())` differ; equal overrides match). Backend-neutral; a different ordinal is covered in anchor 11.
```text
same ordinal, different streams: same_device = true
different default order: same_device = false
different flags override: same_device = false
same flags override: same_device = true
```

**`stream_retag_tensors_01`** (test `retag_tensor_across_streams`): a tensor carries its device value; same-ordinal `to_device` re-tags onto stream B sharing the buffer (`raw` pointer equal, no copy); work on B over A's buffer and an A+B mixed op give exact values. Backend-neutral.
```text
tensor stream changed: true
retagged onto stream B: true
same buffer (zero-copy relabel): true
same_device across streams: true
computed on B: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
mixed A and B inputs: [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
```

**`event_orders_work_01`** (test `event_orders_work`): `CudaEvent::new_f`; `record` on B after B's enqueue captures only prior work; `wait` on A, then work on A; exact result; `synchronize` then `is_complete_f` is true. Backend-neutral.
```text
event complete after synchronize: true
result on A: [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
```

**`sync_scopes_01`** (test `synchronize_scopes`): `device.synchronize()`/`gpu::synchronize` wait that device value's execution stream; tensor `synchronize` (trait method and `gpu::synchronize_tensor`) adds the allocation stream; pinned tensor sync waits the buffer event; `DeviceCudaPinned::synchronize` is a no-op; values readable afterwards. Not a device-wide claim. Backend-neutral.
```text
device sync result: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
tensor sync result: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
pinned tensor sync result: [1.0, 2.0, 3.0, 4.0]
pinned device sync returned
```

**`pinned_allocation_01`** (test `pinned_allocation`): `DeviceCudaPinned::new(0)`; safe `from_vec_f`/`zeros_f`/`full_f`; unsafe `alloc_f` initialized via `as_mut_slice`; `tensor_f`; lengths/contents via `len`/`as_slice`/`to_vec_f`; comment states that reading an uninitialized `alloc_f` result as `T` is undefined behavior. Backend-neutral.
```text
from_vec_f: len 4, [1.0, 2.0, 3.0, 4.0]
zeros_f: [0.0, 0.0, 0.0, 0.0]
full_f: [2.5, 2.5, 2.5, 2.5]
alloc_f (initialized): [9.0, 8.0, 7.0, 6.0]
tensor_f shape: [2, 2]
tensor_f values: [1.0, 2.0, 3.0, 4.0]
```

**`pinned_transfer_01`** (test `pinned_transfer`): borrowing `to_device` and consuming `into_device` pinned->device; device->pinned `to_device`; `synchronize()` (or an accessor) waits the buffer event before `host_view` reads exact values; `into_device`'s pinned source drop waits its event. Backend-neutral.
```text
borrowing to_device, computed and returned: [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
consuming into_device, returned: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
```

**`pinned_host_view_01`** (test `pinned_host_views`): `host_view`/`host_view_mut` are zero-copy (view pointers equal the pinned buffer pointer); a mutable write lands in pinned bytes; a CPU `add` on views writes into pinned memory; the transposed view has shape `[4, 3]`, stride `[1, 4]`, and transposed value mapping. Backend-neutral; the stride values depend on this build's row-major default (section 3).
```text
host_view zero-copy: true
host_view read: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
host_view_mut zero-copy: true
host_view_mut write: [0.0, 1.0, 2.0, 3.0, 4.0, -1.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
CPU op into pinned memory: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
transposed view shape: [4, 3], stride: [1, 4]
```

**`pinned_flags_01`** (test `pinned_flags`): `gpu::pinned_flags::{DEFAULT, PORTABLE, MAPPED, WRITE_COMBINED}` exist and are `0/1/2/4`; a `WRITE_COMBINED` buffer from `PinnedBuffer::with_flags_f` inside `unsafe` has the expected `len`/`byte_len` and is never read on the host. Backend-neutral (driver constants; CUDA runtime not run).
```text
pinned flags: DEFAULT=0, PORTABLE=1, MAPPED=2, WRITE_COMBINED=4
write-combined buffer: len=16, byte_len=128
```

**`stream_pipeline_01`** (test `pipeline_three_streams`): a three-stream H2D/compute/D2H pipeline over pinned input/output chunks equals the same computation run serially on pageable memory, bitwise; no timing is measured. Backend-neutral.
```text
chunks: 4
chunk length: 4096
pipeline equals serial bitwise: true
```

**`stream_two_devices_01`** (test `two_devices`; guard `device_count() >= 2`): with two visible devices, ordinals 0/1 are distinct, `same_device` is false across ordinals, default and fresh streams differ and report ordinals 0/1, pinned devices on different ordinals are distinct, and independent per-ordinal work gives exact values. Backend-neutral code; executed on HIP only (two GPUs here); CUDA compile-only; no cross-ordinal events/transfers.
```text
ordinals: 0 and 1
different devices (same_device = false): true
different default streams: true
fresh streams on ordinals 0 and 1: true
pinned devices on different ordinals: true
ordinal 0 result: [0.0, 2.0, 4.0, 6.0]
ordinal 1 result: [20.0, 22.0, 24.0, 26.0]
```

## 3. Source facts relied on that are not in the fact pack

Paths relative to repo root; `C = crates-device/rstsr-cuda`; external crates from the registry.

- `gpu::device_count()` (prelude funcs; fact pack lists `device_f`/`is_available` only): `C/src/prelude.rs:92`, `C/src/registry.rs:140-145`, facade `rstsr/src/prelude.rs:211-236,238-272`; used by the two-device guard.
- `CudaRuntimeFlags` is `#[non_exhaustive]` with `Default`: `C/src/flags.rs:20-21,65-84`; prelude export `C/src/prelude.rs:61`; used in `stream_same_device_01`.
- `DeviceBaseAPI::set_default_order` and `RowMajor`/`ColMajor`: `C/src/device.rs:710-716`, `rstsr-common/src/flags.rs:53-54,304-305`; used in `stream_same_device_01`.
- `DeviceCudaPinned::tensor_f` builds the layout from `default_order()` (`C/src/pinned/device.rs:121-133`); this build's default is row-major: `rstsr-common/src/flags.rs:58-66` (only `col_major` selects F), `rstsr-common/Cargo.toml:33-34`, `rstsr/Cargo.toml:44-48`, root `Cargo.toml:53` (`rstsr-core` `default-features = false`), and the listing features leave `col_major` off. This explains `pinned_host_view_01` strides `[1, 4]`.
- Numeric `pinned_flags`: `DEFAULT=0` (`C/src/pinned/buffer.rs:19`), `PORTABLE=1`, `MAPPED=2`, `WRITE_COMBINED=4`; CUDA `cudarc-0.19.10/src/driver/sys/mod.rs:260-262`, HIP `hiprc-0.2.1/src/hip/sys/mod.rs:3872-3887` mapped by `hiprc-0.2.1/src/import_as_cuda/driver/sys_gen.rs:70-72`. Fact pack gives names/behaviour only.
- Zero-copy assertion `std::ptr::eq(b.raw(), b_on_b.raw())`: `C/src/conversion.rs:245-261` (same-ordinal branch `DataCow::Ref(DataRef::TrueRef(tensor.raw()))`, lines 249-253); `TensorBase::{device,raw}` at `rstsr-core/src/tensorbase.rs:227,247`.
- Free-function sync equivalence: `gpu::synchronize` calls `device.synchronize()` and `gpu::synchronize_tensor` calls `tensor.synchronize()` (`C/src/sync.rs:64-66,76-78`).
- Core APIs used (not GPU facts, not in fact pack): `rt::arange` (`rstsr-core/src/tensor/creation.rs:142`), `rt::asarray` (`rstsr-core/src/tensor/asarray.rs:357`), `TensorBase::{shape,stride,device,raw}` (`rstsr-core/src/tensorbase.rs:138,144,227,247`); `rt::add`, `to_vec`, `reshape`, `transpose`, `assign` are core APIs via `rstsr/src/prelude.rs:137-143,238-272`.
- Host observation (not source): two RX 9070 GPUs visible per `rocminfo`/`rocm-smi`; `gpu::device_count() >= 2` because `two_devices` ran to completion. The existing HIP two-GPU test gates the same way (`crates-device/rstsr-hip/tests/entry_develop/test_multi_device.rs:29-39`).

## 4. Not verified; what the prose must not claim

Not verified:
- Any **CUDA runtime** behaviour or output: CUDA was compile-only (`--no-run`, fingerprint cuda); the NVIDIA host was offline. CUDA two-GPU behaviour was not run.
- The single-GPU skip path of `stream_two_devices_01` and the GPU-less `require_device!` path were not executed here (two GPUs present); `two_devices` ran with ordinals 0/1.
- `col_major` builds: `pinned_host_view_01` strides `[1, 4]` reflect this build's row-major default; do not generalize those strides to a col-major build.
- `WRITE_COMBINED` host reads, `MAPPED`/`PORTABLE` device mapping, cross-ordinal pinned <-> device transfers, cross-ordinal events, and dropping a stream/device with pending work were not exercised; the anchors assert none of them.
- Only `--test gpu_streams_events` was run; `smoke.rs` and `gpu_compute_policy.rs` were not read, edited, or run.

Prose must not claim:
- That `same_device` compares the stream (it ignores it: `stream_same_device_01`, `C/src/device.rs:700-708`); do not revive the stale `C/src/stream.rs:24-25`.
- That `DeviceCuda::synchronize`/`gpu::synchronize` is a device-wide barrier; it waits only that device value's execution stream. Tensor sync adds the allocation stream; pinned tensor sync waits the buffer event; `DeviceCudaPinned` sync is a no-op.
- That RSTSR's default stream is the CUDA legacy/null stream; anchor 1 shows the per-ordinal registry default stream.
- That device->pinned `to_device` is host-ready on return; `pinned_transfer_01` waits the buffer event (or an accessor) before `host_view`.
- That pinned->device `into_device`/`change_device` is non-blocking; the pinned source's Drop waits its event (comment in `pinned_transfer_01`).
- That cross-ordinal events or transfers are supported, or that `two_devices` exercises them; it only checks ordinal identity and independent work.
- That `WRITE_COMBINED` host reads are verified, or that `MAPPED`/`PORTABLE` map pages to device; `pinned_flags_01` checks only `len`/`byte_len` for write-combined pages.
- Any timing, speedup, benchmark, or accuracy claim: events are created without timing and there is no elapsed-time API; `stream_pipeline_01` asserts bitwise equality only.
- That the numeric `pinned_flags` values are RSTSR-defined constants or CUDA-runtime verified; they are driver allocation bits (`0/1/2/4` in both sources), asserted at HIP runtime and compile-only under CUDA.
- That the anchors are self-contained snippets: trait methods need `CudaSyncAPI`, `TensorPinnedHostViewAPI`, `TensorPinnedHostViewMutAPI` in scope (`use gpu::{...}` outside the anchors), and features are enabled one at a time for this file.

# Phase 2E fact pack — CUDA and HIP streams, events, and pinned memory

Date: 2026-12-19. Repo `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `527386d5` (clean; this scout made no edits and ran no runtime tests). **All facts are source-reading facts; no CUDA/HIP hardware run was performed by this scout.** Writer notes (`PHASE2-GPU-NOTES.md:73-81`) record HIP execution and compile-only CUDA; runtime claims need that evidence.

Citations are relative to the repo root: `C = crates-device/rstsr-cuda`, `H = crates-device/rstsr-hip`, `R = rstsr`, `A = rstsr-agents/adr`, `B = book`. External crates: `cudarc/...` = registry `cudarc-0.19.10`; `hiprc/...` = registry `hiprc-0.2.1`.

---

## 0. Headline answers

- **`same_device` does NOT compare the stream; the book sentence (`B/docs/fundamentals/07-device_selection.mdx:95`) is correct at HEAD.** `C/src/device.rs:704-708` compares ordinal Arc identity, flags as stored, and default order (quote in §2.5). The comment at `C/src/stream.rs:24-25` ("the device value's stream participates in `same_device` strictly") is stale; do not change the book from it.
- **Pinned entry points:** `DeviceCudaPinned::new[_f]` (`C/src/pinned/device.rs:32,37`); `alloc[_f]` (unsafe `:67,77`), `zeros[_f]` (`:82,90`), `full[_f]` (`:95,103`), `from_vec[_f]` (`:108,116`); raw `PinnedBuffer::new_f`/`with_flags_f` (unsafe, `C/src/pinned/buffer.rs:59,71`) + `pinned_flags::{DEFAULT,PORTABLE,MAPPED,WRITE_COMBINED}` (`:14-26`); `DeviceCudaPinned::{tensor_f,tensor}` (`device.rs:121,136`); `pinned::transfer::{h2d_pinned_async,d2h_pinned_async}` (`transfer.rs:15,39`); device/CPU/Faer edges via `to_device`/`into_device`/`change_device` (`conversion.rs:27-188`, Faer `:190-270`); host views `TensorPinnedHostViewAPI::{host_view,host_view_on}` and `TensorPinnedHostViewMutAPI::{host_view_mut,host_view_mut_on}` (`view.rs:19,22,34,37`).
- **Shared vs backend-specific:** all `H/src` files except `lib.rs` are symlinks into `../rstsr-cuda/src/` (`ls -l`; e.g. `H/src/stream.rs -> ../../rstsr-cuda/src/stream.rs`, `H/src/pinned -> ../../rstsr-cuda/src/pinned`). Streams/events/sync/pinned implementation is shared source; `cfg(rstsr_hip)` is set only by `H/build.rs:20-21` (`A/adr-0018-cuda-hip-shared-source.md:26-91`). In the topic files the only behaviour arms are in `event.rs`, `transfer.rs`, `conversion.rs`, `buffer.rs`, `device.rs`, `kernel.rs`, `error.rs`; `pinned/*` has no behavioural HIP arm.

---

## 1. Public API surface and user-facing paths

### 1.1 Facade and import paths

- Features: `R/Cargo.toml:64` `cuda = ["dep:rstsr-cuda"]`, `:66` `hip = ["dep:rstsr-hip"]`, `:68` `hiptensor`, `:71` `cutensor`. `R/src/cuda.rs:11` `pub use rstsr_cuda::prelude;`; `R/src/hip.rs:11,15` `pub use rstsr_hip::prelude;` + `rstsr_hip::DeviceHip`.
- `R/src/prelude.rs:211-236` defines `cuda`/`hip` from backend `rstsr_{funcs,structs,traits}`; `:238-272` (`rt`) re-exports them (`:264,:267`). After `use rstsr::prelude::*;` the paths are **`rt::cuda::<item>` / `rt::hip::<item>`** (also `rstsr::cuda::<item>` / `rstsr::hip::<item>`). Backend groups: `C/src/prelude.rs:30-50` (traits), `:52-82` (structs), `:84-94` (funcs); `H/src/prelude.rs` is a symlink.
- **Backend-neutral spellings:** HIP exports both shared `Cuda*` and canonical `Hip*` aliases (`C/src/prelude.rs:68-81`; `H/support.md:202-204`): `HipBuffer :69`, `DeviceHip :71`, `HipEvent :73`, `HipRuntimeFlags :75`, `DeviceHipPinned :77`, `HipOrdinalObj :79`, `HipStreamObj :81`, `HipSyncAPI :49`; `rstsr_hip::DeviceHip` also at `H/src/lib.rs:81`. CUDA exports only `Cuda*`. Thus `gpu::CudaStreamObj`, `gpu::CudaEvent`, `gpu::CudaSyncAPI`, `gpu::DeviceCudaPinned`, `gpu::PinnedBuffer`, `gpu::pinned_flags`, `gpu::TensorPinnedHostViewAPI`, `gpu::TensorPinnedHostViewMutAPI`, `gpu::synchronize`, `gpu::synchronize_tensor`, `gpu::device_f`, `gpu::is_available` exist under both `rt::cuda` and `rt::hip`; `gpu::DeviceHip` and `Hip*` only under HIP.
- **Trait methods need the trait in scope:** `CudaSyncAPI` (`C/src/prelude.rs:35`) and `TensorPinnedHostView*API` (`:34`); `use rt::cuda::*;` or `use rstsr_cuda::prelude::*;`. `DeviceCuda` has inherent `synchronize`; `DeviceCudaPinned` and tensors only get it through `CudaSyncAPI`.
- **Not in the facade prelude:** `pinned::transfer::{h2d_pinned_async,d2h_pinned_async}` (`C/src/prelude.rs:84-94` omit them; `R/src/cuda.rs:11` forwards only `prelude`). They need the backend crate: `rstsr_cuda::pinned::transfer::...` / `rstsr_hip::pinned::transfer::...` (`C/src/pinned/mod.rs:18-22`, `C/src/lib.rs:957`). `new_stream`, `with_stream`, `set_stream`, `CudaEvent`, `CudaSyncAPI` are reachable via `rt::cuda`/`rt::hip`.
- Raw types: `rstsr_cuda::cudarc` (`C/src/lib.rs:975`); `rstsr_hip::hiprc` and `rstsr_hip::cudarc` (`H/src/lib.rs:76-77`). `CudaStreamObj::inner() -> &Arc<cudarc::driver::CudaStream>`; `CudaEvent::context() -> &Arc<cudarc::driver::CudaContext>` (HIP: `import_as_cuda` aliases).

### 1.2 Device and stream (`C/src/device.rs`, `C/src/stream.rs`)

```rust
impl DeviceCuda { // ordinal: Arc<CudaOrdinalObj>, stream: Arc<CudaStreamObj>, flags: Option<CudaRuntimeFlags>, default_order: FlagOrder (:38-43)
    pub fn new(ordinal: usize) -> Self; pub fn new_f(ordinal: usize) -> Result<Self>; // :48,:53 (ordinal default stream)
    pub fn new_stream_with_ordinal(ordinal: usize) -> Self; / _f -> Result<Self>; // :62,:67 (fresh stream, default flags/order)
    pub fn new_stream(&self) -> Self; / new_stream_f -> Result<Self>;             // :77,:82 (fresh stream, keeps flags/order)
    pub fn with_stream(self, stream: &Arc<CudaStreamObj>) -> Self;               // :95
    pub fn ordinal(&self) -> usize; pub fn ordinal_obj(&self) -> &Arc<CudaOrdinalObj>; // :102,:111
    pub fn stream(&self) -> &Arc<CudaStreamObj>;                                 // :116
    pub fn set_stream(&mut self, stream: Arc<CudaStreamObj>); / _f -> Result<()>; // :129,:135 (ordinal check)
    pub fn flags(&self) -> CudaRuntimeFlags; pub fn flags_override(&self) -> Option<CudaRuntimeFlags>; // :142,:147
    pub fn set_flags_override(&mut self, flags: Option<CudaRuntimeFlags>); // :152; with_flags :158
    pub fn default_stream(&self) -> Arc<CudaStreamObj>; pub fn synchronize(&self); pub fn synchronize_f(&self) -> Result<()>; // :491,:498,:503
}
impl Default for DeviceCuda; // :692 (ordinal 0; panics without GPU)
impl DeviceBaseAPI for DeviceCuda { fn same_device(&self, other: &Self) -> bool; ... } // :700-717
pub fn device(ordinal: usize) -> DeviceCuda; pub fn device_f(ordinal: usize) -> Result<DeviceCuda>; // :824,:829
impl CudaStreamObj { // stream: Arc<CudaStream>, ordinal, + per-stream handles/workspace/poison (:27-56); no Clone (:26)
    pub fn new_f(device: &DeviceCuda) -> Result<Self>; // :60
    pub fn inner(&self) -> &Arc<CudaStream>; // :81
    pub fn wrap(ordinal: usize, stream: Arc<CudaStream>) -> Self; // :87 (test/interop helper)
    pub fn ordinal(&self) -> usize; pub fn synchronize(&self); pub fn synchronize_f(&self) -> Result<()>; // :324,:331,:336
}
impl PartialEq for CudaStreamObj; impl Eq; // :369-374 (inner stream equality)
```

`CudaStreamObj` has no `Clone` (only `Debug`, `:26`); streams are shared via `Arc<CudaStreamObj>` (`C/src/device.rs:38-43`). Per-stream state (`C/src/stream.rs:31-55`, incl. GEMM/cuTENSOR workspaces, cuBLAS/cuSOLVER handles, mantissa slot, linalg poison; accessors `:202,211,219,303,312,318`) means stream choice also selects per-stream state; HIP asserts per-stream poison isolation (`H/tests/entry_develop/test_multi_device.rs:209-221`).

### 1.3 Event and synchronization (`C/src/event.rs`, `C/src/sync.rs`)

```rust
impl CudaEvent { // inner: cudarc::driver::CudaEvent (:20-22); no Clone; Debug only
    pub fn new_f(device: &DeviceCuda) -> Result<Self>; // :30 (device context, CU_EVENT_DISABLE_TIMING)
    pub fn context(&self) -> &Arc<CudaContext>; // :41
    pub fn record(&self, stream: &CudaStreamObj); / record_f -> Result<()>; // :51,:56
    pub fn wait(&self, stream: &CudaStreamObj); / wait_f -> Result<()>; // :69,:74
    pub fn synchronize(&self); / synchronize_f -> Result<()>; // :87,:92
    pub fn is_complete(&self) -> bool; / is_complete_f -> Result<bool>; // :99,:104
}
pub trait CudaSyncAPI { fn synchronize_f(&self) -> Result<()>; fn synchronize(&self); } // sync.rs:11-19
impl CudaSyncAPI for DeviceCuda (:21), DeviceCudaPinned (:28), TensorAny<_,_,DeviceCuda,_> (:35), TensorAny<_,_,DeviceCudaPinned,_> (:49);
pub fn synchronize(device: &DeviceCuda); pub fn synchronize_f(device: &DeviceCuda) -> Result<()>; // :64,:69
pub fn synchronize_tensor<T: CudaSyncAPI>(tensor: &T); pub fn synchronize_tensor_f<T: CudaSyncAPI>(tensor: &T) -> Result<()>; // :76,:81
```

`CudaEvent` semantics (`C/src/event.rs:12-19`, `:96-98`): `record(stream)` captures everything enqueued on `stream` so far; `wait(stream)` makes `stream` wait for that point; `synchronize` blocks the host; `is_complete` queries without waiting (an unrecorded event counts as complete). Events are created with `CU_EVENT_DISABLE_TIMING`; no timing API exists (`:18-19`, `:35`). Sync free functions are in the prelude (`C/src/prelude.rs:93`), e.g. `rt::hip::synchronize` (`H/readme.md:50-57`).

### 1.4 Pinned device, buffers, views, transfers (`C/src/pinned/*`)

```rust
impl DeviceCudaPinned { // ordinal: Arc<CudaOrdinalObj>, base: DeviceCpuSerial (:25-28); no stream/flags/op traits (:13-23)
    pub fn new(ordinal: usize) -> Self; pub fn new_f(ordinal: usize) -> Result<Self>; // device.rs:32,:37
    pub fn ordinal(&self) -> usize; pub fn ordinal_obj(&self) -> &Arc<CudaOrdinalObj>; // :42,:47
    pub fn context(&self) -> &Arc<CudaContext>; pub fn base(&self) -> &DeviceCpuSerial; // :52,:57
    pub unsafe fn alloc_f<T: Copy>(&self, len: usize) -> Result<PinnedBuffer<T>>; // :67; alloc :77
    pub fn zeros_f<T: Copy + ValidAsZeroBits>(&self, len: usize) -> Result<PinnedBuffer<T>>; // :82; zeros :90
    pub fn full_f<T: Copy>(&self, len: usize, value: T) -> Result<PinnedBuffer<T>>; // :95; full :103
    pub fn from_vec_f<T: Copy>(&self, vec: Vec<T>) -> Result<PinnedBuffer<T>>; // :108; from_vec :116
    pub fn tensor_f<T, D>(&self, buf: PinnedBuffer<T>, shape: D) -> Result<Tensor<T, Self, IxD>>; // :121; tensor :136
}
impl DeviceBaseAPI for DeviceCudaPinned; // :152-164 (same_device :153-155)
pub mod pinned_flags { // buffer.rs:14-26
    pub const DEFAULT: u32 = 0; pub const PORTABLE: u32; pub const MAPPED: u32; pub const WRITE_COMBINED: u32; // :19,:21,:23,:25
}
impl<T> PinnedBuffer<T> { // ptr, len, byte_len, one CudaEvent, PhantomData (:41-47)
    pub unsafe fn new_f(ctx: &Arc<CudaContext>, len: usize) -> Result<Self>; // :59
    pub unsafe fn with_flags_f(ctx: &Arc<CudaContext>, len: usize, flags: u32) -> Result<Self>; // :71
    pub fn len(&self) -> usize; pub fn is_empty(&self) -> bool; pub fn byte_len(&self) -> usize; // :93,:98,:103
    pub fn context(&self) -> &Arc<CudaContext>; pub fn event(&self) -> &CudaEvent; // :108,:113
    pub fn wait(&self, stream: &CudaStream); / wait_f -> Result<()>; // :120,:125
    pub fn record(&self, stream: &CudaStream); / record_f -> Result<()>; // :132,:137
    pub fn sync_f(&self) -> Result<()>; pub fn sync(&self); // :142,:147
    pub fn as_slice_f(&self) -> Result<&[T]> where T: Copy; pub fn as_slice(&self) -> &[T] where T: Copy; // :157,:177
    pub fn as_mut_slice_f(&mut self) -> Result<&mut [T]> where T: Copy; pub fn as_mut_slice(&mut self) -> &mut [T] where T: Copy; // :167,:185
    pub fn to_vec_f(&self) -> Result<Vec<T>> where T: Copy; pub fn into_vec_f(self) -> Result<Vec<T>> where T: Copy; // :193,:201
}
impl<T: Copy> Clone for PinnedBuffer<T>; // :223 (deep host memcpy); clone_f :232; impl<T> Drop :243-251 (sync event, free_host)
pub fn h2d_pinned_async<T: Copy>(device: &DeviceCuda, src: &PinnedBuffer<T>) -> Result<CudaBuffer<T>>; // transfer.rs:15
pub fn d2h_pinned_async<T: Copy>(device: &DeviceCuda, src: &CudaBuffer<T>, dst: &mut PinnedBuffer<T>) -> Result<()>; // :39
pub trait TensorPinnedHostViewAPI<'a, T, D> { // view.rs:13-25
    fn host_view(&'a self) -> TensorView<'a, T, DeviceCpuSerial, D>; // :19
    fn host_view_on<B>(&'a self, device: &B) -> TensorView<'a, T, B, D> where B: DeviceAPI<T, Raw = Vec<T>>; // :22
}
pub trait TensorPinnedHostViewMutAPI<'a, T, D> { // :28-40
    fn host_view_mut(&'a mut self) -> TensorViewMut<'a, T, DeviceCpuSerial, D>; // :34
    fn host_view_mut_on<B>(&'a mut self, device: &B) -> TensorViewMut<'a, T, B, D> where B: DeviceAPI<T, Raw = Vec<T>>; // :37
}
```

`host_view*` are implemented for `TensorAny<R,T,DeviceCudaPinned,D>` with `PinnedBuffer<T>` data (`C/src/pinned/view.rs:42-94`). `DeviceCudaPinned` is a transfer endpoint and host-compute source through views only (`C/src/pinned/device.rs:13-23`).

### 1.5 Conversions and buffer/stream hooks

- `DeviceChangeAPI`: pinned->CUDA (`C/src/pinned/conversion.rs:27-68`), CUDA->pinned (`:72-112`), pinned<->CPU serial (`:115-188`), Faer behind `feature = "faer"` (`:190-270`); `Repr = DataOwned<CudaBuffer<T>>` or `DataOwned<PinnedBuffer<T>>`. Same-ordinal CUDA relabel/cross-ordinal copy: `C/src/conversion.rs:187-262` (`change_device` refuses cross-ordinal, `:208-214`).
- `CudaBuffer::{new,new_f}(stream: &Arc<CudaStreamObj>, len)` allocate on that stream (`C/src/buffer.rs:49-72`); `alloc_stream()` returns a **fresh** `Arc<CudaStreamObj>` wrapper each call (`:157-161`). `device_ptr()` records a read event on the allocation stream (`:89-94`); `device_ptr_on(exec)` on the execution stream (`:96-103`); `read_ptr_on(exec) -> (*const T, SyncOnDrop)` requires the caller to hold the guard until the read is enqueued (`:118-130`); `device_ptr_mut()` uses the allocation stream (`:132-137`). `CudaBuffer` wraps `CudaSlice<u8>`; real free is in `CudaSlice::drop` (`:28-32`, `:237-244`).

---

## 2. Behavior, precisely

### 2.1 Default vs explicit streams

- RSTSR's "default stream" is **not** the driver legacy/null stream: each ordinal creates its own non-blocking stream with `ctx.new_stream()` and new devices start on it (`C/src/registry.rs:24-26`, `:47-53`; `C/src/device.rs:47-56`). No RSTSR code calls `CudaContext::default_stream()` (grep); the public `DeviceCuda::default_stream()` (`C/src/device.rs:490-493`) returns this stream and has no test usage. Consequently CUDA legacy-default-stream transitivity and HIP default-stream ordering differences do not apply to RSTSR's default stream.
- `new(ordinal)`/`device_f(ordinal)` use that default stream; `default()` is ordinal 0 and panics without a usable GPU (`C/src/device.rs:692-698`). `new_stream[_f]` clones onto a fresh stream keeping flags override and order (`:74-87`); `new_stream_with_ordinal[_f]` starts from defaults (`:58-72`); alternatively `Arc::new(CudaStreamObj::new_f(&dev)?)` + `with_stream`/`set_stream`. `with_stream`/`set_stream[_f]` accept only a same-ordinal stream (`:129-138`; `set_stream` panics, `_f` returns `DeviceMismatch`).
- Stream changes do not retag existing tensors: every `Storage` carries its own device value (`C/src/device.rs:26-27`). Documented pattern: clone device, `set_stream`, re-tag tensors via `to_device` (`:119-128`). Same-ordinal `to_device` is zero-copy; `into_device`/`change_device` relabel owned data (`C/src/conversion.rs:197-207`, `:217-229`, `:245-254`; HIP asserts pointer and stream-Arc equality at `H/tests/entry_develop/test_multi_device.rs:150-169`).
- `CudaStreamObj::wrap(ordinal, stream)` is a test/interop helper (`C/src/stream.rs:85-86`); it stores the supplied ordinal without validating the stream's context (`:87-99`). Do not present it as a validated constructor.

### 2.2 Asynchronous versus blocking

- Module contract (`C/src/lib.rs:20-23`): every op issues on the device value's stream and returns; host reads synchronize explicitly; buffer frees are stream-ordered on the allocation stream.
- Pageable H2D/D2H and scalar transfers synchronize (`C/src/transfer.rs:31-69`, `:93-160`); `fill_naive` synchronizes (`:326-353`), `memset_zero` is async (`:310-324`); `upload_scalar`/`download_scalar` are async and `pub(crate)` (`:71-91`).
- Pinned<->CUDA edges enqueue copies ordered by the buffer event (`C/src/pinned/conversion.rs:3-6`; `C/src/pinned/mod.rs:13-16`). **However pinned->CUDA `change_device`/`into_device` drop the pinned source, whose `Drop` syncs its event, so they are effectively blocking** (`:36-48`; Drop `C/src/pinned/buffer.rs:243-251`). Borrowing `to_device` returns after enqueue (`:58-67`).
- CUDA->pinned (`to_device`/`change_device`/`into_device`) enqueues D2H and returns; the result is host-ready only after an accessor syncs the event (`C/src/pinned/conversion.rs:70-112`; `test_pinned.rs:265-280` calls `out.synchronize()` first). Dropping the source device buffer relies on read-event/allocation-stream ordering (`C/src/pinned/transfer.rs:31-57`); if the runtime lacks async pools, cudarc's free path synchronizes the allocation stream (`cudarc/src/driver/safe/core.rs:855-878`) — external behavior, not an RSTSR contract.
- CPU serial<->pinned and Faer<->pinned are host copies (`C/src/pinned/conversion.rs:114-188`, `:190-270`).
- Sync scope: device `synchronize` waits only its execution stream (`C/src/sync.rs:21-26`, `:61-63`; `C/src/device.rs:496-505`); CUDA tensor `synchronize` waits execution stream + allocation stream (`:35-47`); pinned tensor `synchronize` waits the buffer event (`:49-59`); `DeviceCudaPinned::synchronize_f` is `Ok(())` (waits nothing, `:28-33`). `CudaEvent::wait` is asynchronous; `synchronize` blocks the host; `is_complete` polls (`C/src/event.rs:12-19`, `:85-106`).

### 2.3 Event waits and ordering

- Automatic foreign-stream ordering for ops: `order_input_raw`/`order_output_raw` (`C/src/kernel.rs:1177-1217`) plus launch read guards (`:1014-1024`, `:1137-1138`). This is why `same_device` need not compare streams (`C/src/device.rs:33-35`).
- Explicit `CudaEvent` is for user-side ordering of raw driver work/pipelines: `let ev = CudaEvent::new_f(&b)?; ev.record(b.stream()); ev.wait(a.stream());` then enqueue on `a` (`C/tests/entry_develop/test_pinned.rs:244-263`). `record` captures prior work only (doc `C/src/event.rs:14-15`); the event stays alive through the waits in the test.
- Cross-ordinal events: HIP pre-checks ordinals in `record_f`/`wait_f` and returns `DeviceMismatch` with a named message (`C/src/event.rs:57-63`, `:75-81`; tested `H/tests/entry_develop/test_multi_device.rs:223-237`). CUDA has no RSTSR pre-check: cudarc's event `record` checks context equality and returns a driver error (`cudarc/src/driver/safe/core.rs:585-590`), mapped to `DeviceError` (`C/src/error.rs:9-16`); `wait` delegates to the driver. Do not claim cross-ordinal events are supported.
- Internal ordering refuses cross-ordinal on HIP with `DeviceMismatch` (`C/src/kernel.rs:1192-1197`, `:1211-1216`). Cross-ordinal D2D uses dedicated peer paths (`C/src/transfer.rs:167-211` HIP: sync source, peer copy, sync destination, no host staging; `:221-274` CUDA: source-context event + context guard + peer retry).

### 2.4 Stream lifetime and ordinal/context binding

- Bound to ordinal/context: `new_f` creates on `device.ordinal_obj().context()` and caches `ordinal = ctx.ordinal()` (`C/src/stream.rs:59-78`); `set_stream_f` enforces equal ordinal (`C/src/device.rs:135-138`); events live on the device context (`C/src/event.rs:29-38`); HIP event record/wait enforce ordinal (`:57-81`); internal ordering refuses cross-ordinal on HIP (`C/src/kernel.rs:1192-1216`).
- Ownership: `CudaStreamObj` owns `Arc<CudaStream>`; `DeviceCuda` owns `Arc<CudaStreamObj>`; `CudaBuffer` (`CudaSlice`) keeps its allocation stream `Arc<CudaStream>` (`C/src/buffer.rs:21-22`; `cudarc/.../core.rs:843-850`). Cloning `DeviceCuda` shares the stream Arc (`C/src/device.rs:24-27`). No RSTSR `Drop` on `CudaStreamObj`; dropping the last Arc drops cudarc's `CudaStream`, which destroys an owned stream (`cudarc/.../core.rs:664-677`; HIP `hiprc/src/hip/safe/core.rs:590-605`). **No RSTSR doc/test guarantees a stream/device dropped with pending work**; keep them alive until `synchronize`, as the tests do (`test_pinned.rs:244-263`, `:283-346`). Drop-ordering evidence exists only for pinned buffers (`test_pinned.rs:202-218`) and temporary device buffers/frees (`test_kernels.rs:3533-3567`, `test_pinned.rs:141-167`).
- First owned stream may synchronize the device when entering multi-stream mode (`cudarc/.../core.rs:720-737`; `hiprc/.../core.rs:286-310`) — external behavior, not an RSTSR contract.
- `CudaOrdinalObj` is canonical per ordinal via a `Weak` registry (`C/src/registry.rs:158-175`); two live devices of one ordinal share it (`test_device_basic.rs:45-55`; HIP also asserts shared default-stream Arc at `test_multi_device.rs:60-71`).

### 2.5 `same_device` — authoritative comparison

`crates-device/rstsr-cuda/src/device.rs:700-708` (shared verbatim by HIP; `DeviceHip` is an alias of the same struct, `H/src/lib.rs:81`):

```rust
impl DeviceBaseAPI for DeviceCuda {
    /// Same ordinal + flags-as-stored + order. The execution stream is NOT
    /// compared: stream differences are an op-level ordering concern
    /// (event record/wait on foreign-stream inputs), not a type-level gate.
    fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ordinal, &other.ordinal)
            && self.flags == other.flags
            && self.default_order == other.default_order
    }
```

- Compared: (a) `Arc` identity of the registry-canonical per-ordinal object (`C/src/device.rs:29-30`, `:704-705`); (b) flags **as stored**, so `None` vs `Some(default)` differ even when the resolved global matches (`:31`; `test_device_basic.rs:65-73`); (c) `default_order` (`:32`, `:707`). Stream is excluded (`:34-35`, `:702-703`). `DeviceCudaPinned::same_device` is ordinal Arc ptr-eq && `base.same_device` (`C/src/pinned/device.rs:152-155`).
- Ops assert this identity, e.g. matmul (`C/src/device.rs:373-374`) and tensordot (`C/src/einsum/tensordot.rs:147`); same-ordinal relabel needs no copy because order/flags/stream are not identity (`C/src/conversion.rs:202-207`, `:222-229`).
- **Conflict to report:** `C/src/stream.rs:24-25` says the device value's stream participates in `same_device` "strictly", and `C/src/lib.rs:10` calls `CudaStreamObj` "user-visible, strictly compared". Both are contradicted by the code and tests. `CudaStreamObj`'s own `PartialEq` compares the inner `CudaStream` (handle + context, `cudarc/.../core.rs:656-662`), i.e. stream identity, not device identity (`C/src/stream.rs:369-374`). `B/.../07-device_selection.mdx:95` stands; optional refinement: "ordinal identity" = `Arc` ptr-eq of the per-ordinal object.

---

## 3. Pinned memory: allocation, ownership, non-blocking, safety

### 3.1 Allocation, ownership, drop

- Pages are byte-allocated with `cuMemHostAlloc` (`C/src/pinned/buffer.rs:28-32`, `:86-88`); `PinnedBuffer` stores `ptr`, logical `len`, `byte_len`, one `CudaEvent`, `PhantomData` (`:41-47`); zero-length keeps a `T`-aligned dangling pointer (`:81-85`). `DeviceCudaPinned` = ordinal's context-pinning identity + `DeviceCpuSerial` base; no stream/flags/op traits (`C/src/pinned/device.rs:13-23`).
- Unsafe allocation (`PinnedBuffer::{new_f,with_flags_f}`, `DeviceCudaPinned::{alloc[_f]}`) requires initializing every element before reading as `T` (`C/src/pinned/buffer.rs:50-71`; `device.rs:61-79`). Safe initialized forms: `zeros[_f]`, `full[_f]`, `from_vec[_f]` (`device.rs:81-118`). `with_flags_f` selects `pinned_flags` (`buffer.rs:14-26`); `new_f` uses `DEFAULT`.
- One event per buffer, created with `CU_EVENT_BLOCKING_SYNC` (host waits sleep) (`buffer.rs:76-80`). Ordering model (`C/src/pinned/mod.rs:13-16`, `buffer.rs:33-39`): copies wait for the buffer event, enqueue, then record the event; every host access syncs the event first. Sequential cross-stream use is safe; simultaneous use by two streams is not, and is not detected.
- `Clone` is deep host memcpy (`:223-241`); `into_vec_f` copies then frees (`:200-206`); `Drop` syncs the event then `free_host` if non-empty (`:243-251`). `Send`/`Sync` follow `T` (`:259-265`). `DeviceCudaPinned` is cheap-clone.
- `WRITE_COMBINED` = "fast device writes, uncached host reads" (`:24-25`). Its only test is construction + `byte_len`, with a comment that it is never read (`test_pinned.rs:342-345`); the bench uses it only as a D2H timing target (`bench_streaming.rs:243-254`, `:126-137`). `MAPPED`/`PORTABLE` are only constants; no RSTSR code forms a device pointer from pinned pages (grep).

### 3.2 Non-blocking preconditions (`C/src/pinned/transfer.rs:12-57`)

- **H2D** (`h2d_pinned_async`, `:15-29`): allocate device buffer on `device.stream()`, then for non-empty data `src.wait_f(stream)` → enqueue `memcpy_htod_async` from initialized pinned bytes → `src.record_f(stream)`; returns immediately. Preconditions: page-locked initialized source, a `DeviceCuda` stream, event tracking for prior uses. Output is usable on that stream now; foreign-stream use is ordered by op guards.
- **D2H** (`d2h_pinned_async`, `:39-57`): asserts equal lengths (`InvalidValue`, `:40`); if non-empty, `dst.wait_f` (`:44`), source allocation stream ordered before execution (`order_input_raw`, `:46`), read event recorded on the source (`:48`), `memcpy_dtoh_async` into `dst.uninit_bytes_mut()`, then `dst.record_f` (`:55`). Host readiness requires a host accessor/`sync`.
- Non-blocking conversion edges: borrowing `to_device` both ways (`conversion.rs:58-67`, `:102-111`); `into_device`/`change_device` from pinned block at the pinned source's drop (`:36-48`); CPU<->pinned are host copies (`:114-188`).
- Pinned buffers take raw `&CudaStream` (`dev.stream().inner()`), unlike `CudaEvent` which takes `&CudaStreamObj`. No ordinal check between pinned device and CUDA device in the conversions (`conversion.rs:102-111`); only same-ordinal cases are tested. Do not claim cross-ordinal pinned<->device transfers.

### 3.3 Host access, host views, safety, misuse

- All safe accessors sync the event first: `as_slice[_f]`, `as_mut_slice[_f]`, `to_vec_f`, `into_vec_f` (`C/src/pinned/buffer.rs:156-206`), `clone_f` (`:232-240`), `sync[_f]` (`:141-149`); `event()` exposes the event (`:112-115`).
- `host_view`/`host_view_mut` are zero-copy views preserving layout, returning `TensorView(..., DeviceCpuSerial, D)` / `TensorViewMut`; `*_on` renders on any `Raw = Vec<T>` device (`C/src/pinned/view.rs:8-40`). Each call invokes `self.raw().sync()` first (`:56`, `:83`); a CPU op on the view writes straight into pinned memory (`test_pinned.rs:56-93`).
- Safety argument (`view.rs:57-62`, `:84-90`): the view forms `Vec::from_raw_parts(ptr, len, len)` inside `ManuallyDrop` (never deallocated or resized) and borrows the pinned buffer for `'a`; the event sync means no DMA touches the bytes. It is a safe method; `host_view` needs `&self`, `host_view_mut` needs `&mut self`.
- Stated non-guarantees/misuse: simultaneous use of one buffer by two streams is unsafe and undetected (`C/src/pinned/mod.rs:13-16`, `buffer.rs:36-37`); reading uninitialized `alloc`/`new_f` output is UB (safety contract above); `WRITE_COMBINED` host reads are uncached (`buffer.rs:24-25`). Explicit errors: length mismatch = `InvalidValue` (`transfer.rs:40`); driver errors map to `DeviceError`/`MemoryError` (`C/src/error.rs:9-34`, pinned alloc `buffer.rs:87`); HIP cross-ordinal event record/wait = `DeviceMismatch` (`event.rs:57-81`); `set_stream` ordinal mismatch = `DeviceMismatch` (`device.rs:135-138`); cross-ordinal peer-copy failure is a named `DeviceError` (`transfer.rs:196-200`, `:259-263`).

---

## 4. CUDA versus HIP: shared source, backend arms, underlying crates

### 4.1 Shared vs real files (`ls -l` + ADR-0018)

- All `H/src/*.rs` except `lib.rs` are symlinks into `../rstsr-cuda/src/`; `H/src/pinned` is a directory symlink. `H/tests/entry_develop/test_pinned.rs`, `test_device_basic.rs`, `test_kernels.rs`, `test_host_read.rs` etc. are symlinks; `test_multi_device.rs` is HIP-owned. `A/adr-0018...:26-49` makes CUDA the physical source; `:34-36` makes `cfg(rstsr_hip)` a build fact set by `H/build.rs:20-21`; `:89-92` requires real crate roots/build/docs/test entries.
- No runtime HIP arm in `sync.rs`, `pinned/mod.rs`, `pinned/conversion.rs`, `pinned/view.rs`, `pinned/device.rs` (only import alias `:8-10`), `pinned/transfer.rs` (alias `:9-11`); `stream.rs` only import alias (`:14-16`; cutensor fields are a feature, not HIP); `pinned/buffer.rs` only alias (`:8-10`, `:15-16`). `pinned` allocation/copy/host-view behavior is fully shared.

### 4.2 Exhaustive backend-arm inventory in topic files

- `C/src/event.rs`: alias `:7-9`; `record_f` HIP ordinal pre-check `:57-63`; `wait_f` HIP ordinal pre-check `:75-81`; `new_event_flags` CUDA keeps `CUevent_flags` / HIP casts to `u32` `:115-124` (hiprc `new_event` takes `Option<u32>`, `hiprc/src/hip/safe/core.rs:365-374`; cudarc takes `Option<CUevent_flags>`, `cudarc/.../core.rs:551-562`).
- `C/src/transfer.rs`: alias `:14-16`; CUDA/HIP cross-ordinal dispatch `:142-151`; HIP peer path `:167-211`; CUDA peer path `:221-308`.
- `C/src/conversion.rs`: cross-ordinal `into_device` `:233-241` (CUDA drops source and restores destination context; HIP transfers directly).
- `C/src/buffer.rs`: `leak_ptr` pointer adaptation `:173-180`.
- `C/src/device.rs`: Display `:811-819` (`hip:`/`cuda:`); arch/capability/HIP cutensor/diagnostics `:542-552`, `:623-626`, `:875-878`, `:967-983`, `:1052-1062`, `:1088-1106` — not stream/`same_device`.
- `C/src/error.rs:4-34`: "HIP"/"CUDA" message prefixes. `C/src/kernel.rs:1192-1197`, `:1211-1216`: refuse cross-ordinal event ordering on HIP. `C/src/backend.rs`: backend names and `PINNED_PREFIX` (`:58` hip-pinned, `:112` cuda-pinned). `C/src/prelude.rs:37-49`, `:67-81`: `Hip*` aliases.
- Shared, no arm: `same_device`; stream creation/clone; same-ordinal event record/wait; all `CudaSyncAPI` impls; pinned allocation/event/view code.

### 4.3 Underlying cudarc / hiprc mapping

Shared code spells `cudarc::...`; HIP aliases `hiprc::import_as_cuda as cudarc` (generated for cudarc 0.19.10; `hiprc/src/import_as_cuda/mod.rs:1-36`, `hiprc/docs/compat/cudarc-0.19.10.md`). HIP support for streams/events/pinned is stated at `H/support.md:95-98`, `H/readme.md:3-6`; canonical aliases at `H/support.md:202-204`.

| RSTSR item | CUDA (cudarc) | HIP (hiprc) | Notes |
|---|---|---|---|
| `CudaStreamObj`/`HipStreamObj` | `driver::CudaStream` (`C/src/stream.rs:12-16`) | `hip::safe::core::HipStream` via alias | both via `ctx.new_stream()`: `cudarc/.../core.rs:720-737`, `hiprc/.../core.rs:303-310` (`hipStreamNonBlocking`) |
| `CudaEvent`/`HipEvent` | `driver::CudaEvent` (`event.rs:6,20-22`) | `hip::safe::core::HipEvent` | `new_event`: CUDA enum vs HIP `u32`; flags adapted `event.rs:115-124` |
| `CudaSyncAPI`/`HipSyncAPI` | RSTSR trait | same | `C/src/sync.rs:10-83` |
| `DeviceCuda`/`DeviceHip` | `CudaContext` retained primary context | `HipContext` = device handle (no CUDA contexts; `hiprc/docs/compat/...:14-17`) | per-ordinal registry `C/src/registry.rs:14-53` |
| `CudaBuffer`/`HipBuffer` | `CudaSlice<u8>` (`buffer.rs:28-32`) | `HipSlice<u8>` | free on slice drop: async pool or alloc-stream sync (`cudarc/.../core.rs:855-878`; `hiprc/.../core.rs:945-980`) |
| `PinnedBuffer` | `result::malloc_host`/`free_host` (`pinned/buffer.rs:86-88`, `:248`) | `hip::result::malloc_host`/`free_host` (`hiprc/.../hip/result.rs:383-390`; compat `:2346,:2360`) | one RSTSR event per buffer; flag values are HIP's on HIP (`hiprc/docs/compat/...:21`) |
| pinned copies | `result::memcpy_htod_async`/`memcpy_dtoh_async` (`pinned/transfer.rs:8,24,51`) | adapted wrappers (`hiprc/docs/compat/...:2372-2376`) | shared body |
| `to_device` etc. | `memcpy_dtod_async` (`transfer.rs:156`) | adapted `memcpy_dtod_async` | cross-ordinal arms differ (§4.2) |
| stream/event wait | `CudaStream::wait` (`cudarc/.../core.rs:821-830`) | `HipStream::wait` (`hiprc/.../core.rs:634-640`) | HIP checks context, returns invalid handle; RSTSR pre-checks ordinals first |

Backend differences: HIP cross-ordinal event `record_f`/`wait_f` → `DeviceMismatch` (`C/src/event.rs:57-81`; tested); CUDA has no pre-check and would surface a driver error as `DeviceError` (`C/src/error.rs:9-16`; INFERRED, untested). HIP cross-ordinal D2D is a peer copy with source/destination sync and named `DeviceError` on failure, no host staging (`C/src/transfer.rs:162-211`; `H/tests/README.md:632-638`); CUDA uses context events + peer-enable recovery (`transfer.rs:221-274`; `C/tests/README.md:137-143`). **Never infer HIP runtime support from CUDA source alone**; shared design is not a hardware run.

---

## 5. Existing test evidence inventory

Gating: all tests below are plain `#[test]` (no `#[ignore]`) in `entry_develop`. `require_device!` skips with a printed message when `crate::backend::registry::is_available()` is false (`C/tests/entry_develop/test_pinned.rs:15-26`, `test_device_basic.rs:29-36`; `test_kernels.rs:52-62` uses `catch_unwind`). A green GPU-less run means **nothing ran** (`C/src/lib.rs:853-857`). Run with `--test-threads=1` on every host (`C/tests/README.md:1-9`, `H/tests/README.md:1-8`); CUDA build needs `nvcc` or `CUDARC_CUDA_VERSION` (`C/src/lib.rs:836-850`, `C/readme.md:9-12`), HIP run needs the ROCm loader path (`H/readme.md:14-24`). `RSTSR_DEV` is **not** a CUDA/HIP gate (only CPU BLAS build scripts, e.g. `crates-device/rstsr-openblas/build.rs:3-8`). Commands: `cargo test -p rstsr-cuda --test entry_develop [filter] -- --test-threads=1` (`C/src/lib.rs:836-837`; `C/tests/README.md:638-641`; `test_pinned` at `C/src/lib.rs:847`); HIP analogous (`H/tests/README.md:44-52`).

### 5.1 `entry_develop::test_pinned` — shared (symlinked), needs 1 GPU

`C/tests/entry_develop/test_pinned.rs`; all plain tests with `require_device!`. `pinned_faer_host_view_on` is `#[cfg(feature = "faer")]` (not in default run).

| Test (`:line`) | Asserts |
|---|---|
| `pinned_buffer_roundtrip` `:33` | `from_vec_f`/`zeros_f`/`full_f`/clone/`into_vec_f`/`to_vec_f`, storage `get_index`, pinned->CPU copy |
| `pinned_host_views_read_write_and_cpu_ops` `:57` | `host_view` zero-copy pointer equality; `host_view_mut` writes visible; CPU `rt::add` on views; transposed view layout |
| `pinned_cuda_roundtrip_default_and_side_stream` `:96` | pinned<->CUDA both ways on default and `new_stream()`; `into_device`; CPU<->pinned |
| `pinned_faer_host_view_on` `:130` (`faer`) | `host_view_on(&DeviceFaer)` and Faer copy edge |
| `foreign_stream_temporary_source_ordered` `:142` | temp on S2 retagged to S0, D2H on S0 x100 iterations with S2 churn; ordering |
| `noncontiguous_pinned_layout_transfers_byte_equal` `:174` | transposed pinned view transfers byte-equal both ways |
| `empty_pinned_buffer` `:189` | zero-length roundtrip |
| `drop_with_in_flight_d2h_is_safe` `:203` | raw `d2h_pinned_async` then immediate drop of destination; Drop waits for DMA, reallocation clean |
| `stream_api_without_set_stream` `:221` | `new_stream`, `new_stream_with_ordinal`, `with_stream`; distinct stream Arcs; `same_device` true across streams; cross-stream result correct |
| `event_orders_copy_behind_foreign_kernel` `:245` | `CudaEvent::new_f`, record on B, wait on A; `d2h_pinned_async` correct; `is_complete_f` |
| `synchronize_readiness` `:266` | tensor/device/pinned `synchronize`, buffer event `is_complete_f`, `DeviceCudaPinned` no-op; values readable |
| `pipeline_three_streams_bitwise_equals_serial` `:283` | 3 streams, pinned in/out, per-chunk issue + drop; bitwise equality to serial; constructs `WRITE_COMBINED` buffer (`:342-345`) |

### 5.2 `test_device_basic` (shared), `test_kernels` (shared), two-GPU, others

- `test_device_basic.rs`: `registry_identity` `:45` (ordinal Arc ptr-eq, two `new(0)` are `same_device`, Display); `same_device_matrix` `:58` (order `:63-65`, flags-as-stored `:66-73`, **stream not compared** `:74-79`); `transfers_cuda_cpu` `:170` (same-ordinal relabel zero-copy, `same_device` despite target order difference).
- `test_kernels.rs`: `same_device_relaxed_streams` `:241-256` (different streams, same ordinal → `same_device` `:249`; cross-stream `add` correct `:250-256`); `mixed_stream_assign` `:259` (produce on A, assign on B, host read correct); `cross_stream_ordering_loop` `:379` (50 iterations: A produces, B consumes via `assign`/add); `inplace_after_stream_retag` `:498` (alloc S1, retag S2, in-place `sin`, host read correct); `set_index_orders_against_execution_stream` `:520` (raw D2D/H2D work on S2 then `set_index`; expects `[7,1,2,3]`); `vecdot_empty_from_offset_strided_foreign_stream` `:861` and `vecdot_nonempty_from_dense_foreign_stream` `:880` (dst on S1, kernel runs on S2; host result correct); `foreign_stream_temporary_kernel_input_ordered` `:3535-3567` (S2 temporary consumed by long S0 kernel chain and freed while pending; read events keep results correct). Also `cross_stream_execute` (`test_cutensor_wrap.rs:968`), `inplace_cross_stream_is_ordered` (`test_matmul_policy.rs:1124`), `indexing_foreign_stream_ordering` (`test_indexing.rs:3677`), `sorting_foreign_streams_and_pending_producer` (`test_sorting.rs:1162`), `searching_foreign_streams_and_pending_producer` (`test_searching.rs:823`), `unique_foreign_streams_and_prior_work` (`test_unique.rs:2526`), `tri_foreign_stream_*` (`test_tri.rs:756,795`).
- `test_host_read.rs` (shared, needs 1 GPU; inline `if !is_available()` skip in each test, not a macro): `test_col_major_operand_to_row_major_cpu` `:24` (col-major operand reaches CPU in row-major order with correct values/strides), `test_padded_operand_reads_visible_window` `:48` (padded operand reads only visible rows), `test_col_major_device_reads_device_order` `:66` (device-order read). Not a stream/pinned test, but relevant when claiming "host read synchronizes and respects layout".
- CUDA two-GPU `entry_develop::test_multi_device` (`C/tests/entry_develop/test_multi_device.rs:35-99`, CUDA-only per `C/tests/README.md:134-143`): needs 2 devices, else skips (`:10-23`); `RSTSR_CUDA_REQUIRE_TWO_GPUS=1` makes it a hard failure (`:16-18`); asserts canonical contexts/streams, allocation-stream ordinals, context restoration (`:30-33`), exact bidirectional copies, pending-source ordering; prints `RSTSR_CUDA_TWO_GPU_PASS` (`:98`).
- HIP two-GPU `entry_develop::test_multi_device` (`H/tests/entry_develop/test_multi_device.rs:42-244`, real file): needs 2 HIP devices (`:29-39`), `RSTSR_HIP_REQUIRE_TWO_GPUS=1` hard failure (`:34-36`); asserts canonical contexts/default-stream Arcs (`:60-71`), fresh streams and allocation-stream handles (`:73-90`), same-ordinal zero-copy relabel plus default-order `same_device` false (`:150-169`), cross-ordinal `change_device` `DeviceMismatch` naming `into_device` (`:171-175`), exact peer copies (`:177-193`), pending-source ordering (`:195-207`), per-stream poison isolation (`:209-221`), same-ordinal events + cross-ordinal `record_f`/`wait_f` `DeviceMismatch` (`:223-237`); prints `RSTSR_HIP_TWO_GPU_PASS` (`:243`); summary at `H/tests/README.md:619-640`.
- `--lib`: `stream::tests::cusolver_handle_is_per_stream` (`C/src/stream.rs:382-399`, skips if unavailable; per-stream handle caching); `transfer::cuda_peer_tests::peer_status_decisions_are_explicit` (`C/src/transfer.rs:360-369`, `not(rstsr_hip)`, pure, runnable without GPU); `device.rs` `capabilities_tests` (`:844-1106`, pure, not stream). Facade tests `test_cuda_prelude`/`test_hip_prelude` (`R/src/lib.rs:119-121`, `:191-193`, feature-gated; skip without device; check `rt::cuda::synchronize` / `rt::hip::synchronize` paths and round-trips, `:132-159`, `:201-229`).
- Benches (`harness = false`, need GPU; timing evidence only): `C/benches/bench_streaming.rs` (skip `:219`; output equality + timing ratio asserts `:343-356`), `C/benches/bench_matmul_stream.rs` (skip `:39-43`; correctness/timing asserts `:231-238`; event issue-order caveat `:16-21`). Never quote their numbers as portable facts.
- Doctests: none in the topic modules; `C/src/prelude.rs:5-16` is a compile-only example. `C/tests/README.md:204` notes 27 `--doc` doctests from other modules.
- **Evidence gaps:** dropping a device/stream/event with pending work; cross-ordinal events on CUDA; `DeviceCuda::default_stream()`; user-side `PinnedBuffer::{wait,record}`; `DeviceCudaPinned::same_device`; cross-ordinal pinned<->device; `PORTABLE`/`MAPPED`; `WRITE_COMBINED` host reads; `synchronize_tensor[_f]` free functions (tests call methods, not free fns).

---

## 6. Uncertainties / must-not-claim without device-gated evidence

1. **No runtime run by this scout.** Shared source + support docs establish design intent, not runtime behavior. CUDA is compile-only in the writer's notes; run `test_pinned`, `test_device_basic`, `test_kernels` (and the two-GPU tests) on each named host before calling behavior observed.
2. **Do not "correct" `same_device` stream exclusion**; `C/src/device.rs:700-708` is authoritative. The stale claim is `C/src/stream.rs:24-25`.
3. **Do not claim stream/device drop waits for pending work.** Only pinned `Drop` (`C/src/pinned/buffer.rs:243-251`) and stream-ordered buffer frees are documented/tested. Recommend explicit synchronize before dropping.
4. **Do not say `DeviceCuda::synchronize` syncs the ordinal/device**; it waits only that device's execution stream (`C/src/sync.rs:21-26`, `:61-63`). Tensor sync adds the allocation stream (`:35-47`); pinned tensor sync waits the buffer event (`:49-59`); `DeviceCudaPinned` sync is a no-op (`:28-33`).
5. **Do not claim D2H-to-pinned is host-ready on return from `to_device`**; host accessors sync the event (`test_pinned.rs:265-280`; `C/src/pinned/view.rs:56`).
6. **Do not call pinned->CUDA `into_device`/`change_device` non-blocking**; the pinned source's Drop syncs (`C/src/pinned/conversion.rs:36-48`).
7. **Do not claim cross-ordinal events/pinned transfers are supported.** HIP event record/wait refuses (`C/src/event.rs:57-81`); CUDA has no pre-check. Pinned conversions do not validate ordinals (`C/src/pinned/conversion.rs:102-111`).
8. **Do not present `MAPPED`/`PORTABLE` as mapped/cross-context device access**; only constants exist. Do not claim `WRITE_COMBINED` host-read correctness or speed (test never reads it, `test_pinned.rs:342-345`).
9. **Do not generalize "every op is async".** Host reads, pageable transfers, `dtod_full`, `fill_naive`, and some device-crate ops sync (`C/src/lib.rs:20-23`, `C/src/transfer.rs:93-160`, `:326-353`; `H/support.md` op sections). Scope claims to the stream/transfer layer and link device-crate docs.
10. **Do not infer HIP support/behavior from CUDA** (or vice versa): shared code is not a hardware run; tested configs differ (`H/readme.md:14-24`, `H/support.md:14-26`; HIP tested on two RX 9070 `gfx1201`, ROCm 10.2/HIP 7.17).
11. **First-stream device synchronization and stream-destroy behavior are cudarc/hiprc behavior**, not RSTSR API contracts (`cudarc/.../core.rs:720-737`, `:664-677`; `hiprc/.../core.rs:286-310`, `:590-605`).
12. **Do not quote bench ratios/absolute timings** without a named hardware run (`bench_streaming.rs:343-356`, `bench_matmul_stream.rs:231-238`). **Do not quote event timing**: no elapsed-time API; events use `CU_EVENT_DISABLE_TIMING` (`C/src/event.rs:18-19`, `:35`).
13. **`CudaStreamObj::wrap` is not a validated constructor** (`C/src/stream.rs:85-99`); `DeviceCuda::new(0)`/`default()` panic without a GPU (`C/src/device.rs:48-56`, `:692-698`).
14. **Do not say CUDA cross-ordinal event misuse returns `DeviceMismatch`**; only HIP's pre-check does; CUDA would map a driver error to `DeviceError` (`C/src/error.rs:9-16`; INFERRED, untested).

---

## 7. Candidate teaching order (10 bullets)

1. Execution model first: ops enqueue on the device value's stream and return; host reads sync; frees are ordered on the allocation stream (`C/src/lib.rs:20-23`).
2. One ordinal, many streams: RSTSR's per-ordinal non-blocking "default" stream (`C/src/registry.rs:24-26`, `:47-53`), then `new_stream`/`with_stream`/`set_stream`; tensors carry a device value, re-tag with `to_device` (`C/src/device.rs:58-140`; `C/src/conversion.rs:245-261`).
3. Why `same_device` ignores the stream: identity = ordinal object + flags as stored + default order; cross-stream ops order themselves (`C/src/device.rs:29-35`, `:700-708`; `test_kernels.rs:241-256`). State that the book sentence stands.
4. Automatic ordering vs explicit events: `order_input_raw`/`order_output_raw` (`C/src/kernel.rs:1177-1217`) vs `CudaEvent` record/wait for raw work (`C/src/event.rs:12-19`; `test_pinned.rs:245-263`); `record` captures prior work.
5. Synchronization vocabulary: `is_complete`/`synchronize` on events vs stream/device/tensor sync and each one's scope (`C/src/sync.rs:21-59`; `C/src/device.rs:496-505`); `DeviceCudaPinned` waits nothing.
6. Blocking vs non-blocking transfer table: pageable blocks; pinned borrowing `to_device` enqueues; pinned consuming `into_device` blocks at drop; D2H into pinned is host-ready after event sync (`C/src/transfer.rs:93-160`; `C/src/pinned/conversion.rs:26-112`).
7. Pinned allocation/ownership/drop: `DeviceCudaPinned`, `PinnedBuffer`, safe vs unsafe allocators, one event per buffer, sync-then-free (`C/src/pinned/device.rs:61-118`; `C/src/pinned/buffer.rs:28-47`, `:243-251`); flag caveats.
8. The non-blocking pipeline recipe: 3 streams, pinned in/out, per-chunk issue, drop ordering, and why issue order matters; cite `test_pinned.rs:283-346`, `bench_streaming.rs:7-23` (no numbers), `test_kernels.rs:3535-3567`.
9. Host access through views: `host_view`/`host_view_mut`, layout-preserving zero-copy, sync-first, borrow rules, simultaneous-stream non-guarantee (`C/src/pinned/view.rs:8-66`; `C/src/pinned/mod.rs:13-16`; `test_pinned.rs:56-93`).
10. CUDA/HIP translation and evidence boundary: shared source + `Cuda*`/`Hip*` spellings; real backend arms (event pre-check, peer-copy path, flag encoding); what may be claimed from source vs what needs a named hardware run (`A/adr-0018...:26-91`; `H/support.md:95-98`; `C/src/event.rs:57-81`; `C/src/transfer.rs:142-211`).

---

## 8. Sources consulted

Shared topic source: `C/src/{stream,event,sync,device,transfer,buffer,conversion,error,registry,prelude,prelude_dev,backend,lib}.rs`, `C/src/pinned/*`, `C/src/kernel.rs` (ordering), `C/src/einsum/tensordot.rs`. HIP: `H/src/lib.rs`, `H/build.rs`, `H/Cargo.toml`, `H/readme.md`, `H/support.md`, `H/tests/README.md`, `H/src` symlinks. Tests/benches: `C/tests/entry_develop/{main,test_pinned,test_device_basic,test_host_read,test_kernels,test_multi_device}.rs`, `C/tests/README.md`, HIP `test_multi_device.rs`, `C/benches/{bench_streaming,bench_matmul_stream}.rs`, `C/examples/arch.rs`, `R/src/{lib,prelude,cuda,hip}.rs`, `R/Cargo.toml`. ADR/book/plan: `A/adr-0018-cuda-hip-shared-source.md` (skimmed 0013/0015), `B/docs/fundamentals/07-device_selection.mdx:89-104`, `ROADMAP.md:190-209`, `PHASE2-GPU-NOTES.md:1-90`. External mapping only: `cudarc-0.19.10/src/driver/safe/core.rs`; `hiprc-0.2.1/src/{hip/safe/core.rs,hip/result.rs,import_as_cuda/mod.rs}` and `hiprc-0.2.1/docs/compat/cudarc-0.19.10.md`.

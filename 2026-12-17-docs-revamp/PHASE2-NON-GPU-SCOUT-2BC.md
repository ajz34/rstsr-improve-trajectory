# PHASE2-NON-GPU-SCOUT-2BC

Date: 2026-12-19
Scope: Phase 2 non-GPU package, tasks 2B (tensor and device conversion) and 2C
(device-order interoperability at algorithm boundaries).
Repository: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp` (HEAD `3fcb06a4`).
Working-tree version: `0.11.0-alpha.1` plus doc commits.
Listing execution version: `rstsr` / `rstsr-core` `0.10.4` from crates.io
(`book/Cargo.lock`).

Files touched (only these):
- appended to `book/listings/features-default/tests/structure_and_ownership.rs`
  (6 new tests, 6 new anchors; existing anchors/tests unchanged);
- new file `book/listings/features-default/tests/device_order_interop.rs`
  (8 new tests: 6 required anchors plus 2 supporting panic anchors);
- this report.

No `.mdx`, `sidebars.js`, `book/Cargo.toml`, or `book/Cargo.lock` file was touched.
`cargo fmt` was not run. No commits, pushes, fetches, rebases, or worktrees were made.

## 0. Result summary

Test command (from `book/`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test structure_and_ownership \
  --test device_order_interop -- --test-threads=1
```

Result:
- `structure_and_ownership`: 10 passed, 0 failed (4 pre-existing + 6 new).
- `device_order_interop`: 8 passed, 0 failed (6 required + 2 `#[should_panic]` support anchors).

All new anchors satisfy the hard rule: every assertion appears before the first
`println!` of that anchor. A scripted check over all anchors found zero
assertions after the first print in the new anchors. (Two pre-existing anchors in
`structure_and_ownership.rs`, `to_vec` and `to_scalar`, have assertions after
their prints; those were left untouched because the scope is append-only.)

## 1. Source evidence (working tree and 0.10.4)

Registry path abbreviation below: `reg/` =
`~/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/`. Line numbers for 0.10.4
refer to `reg/rstsr-core-0.10.4/src/...` etc.

### 1.1 `to_device`, `into_device`, `change_device` and `_f` forms

Working tree:
- `rstsr-core/src/tensor/device_conversion.rs:41` trait `TensorDeviceChangeAPI`.
- `:53` `change_device_f`, `:58` `into_device_f`, `:63` `to_device_f`.
- `:80` `change_device`, `:100` `into_device`, `:121` `to_device`.
- `:126-149` trait impl for `TensorAny`; dispatch to `B::change_device` etc.
- `:13-40` doc contract: the three forms differ in consumption and result
  representation; `change_device` keeps the device pair's `Repr`, `into_device`
  always returns owned, `to_device` returns `ReprTo`; layout is decided by the
  device implementation, not a `same_device` check; result layout never follows
  the target device default order; `into_device` on a host pair whose layout does
  not cover storage gathers in `TensorIterOrder::K` layout; `same_device`
  compares default order too.

0.10.4:
- `rstsr-core/src/tensor/device_conversion.rs:13` trait, `:22-24` fallible forms,
  `:26`, `:33`, `:40` infallible forms, `:45-68` impl. Signatures and dispatch
  match the working tree; only doc text differs.

Per-device CPU conversion implementations:
- `DeviceCpuSerial`:
  - working tree `rstsr-core/src/device_cpu_serial/conversion.rs:4-38`;
    `change_device` at `:13-22` re-homes via `Storage::new(data, device.clone())`
    (`:19`), `into_device` at `:24-30` calls `tensor.into_owned()` (`:28`) then
    `change_device`, `to_device` at `:32-38` makes a view then calls
    `change_device`.
  - 0.10.4 `device_cpu_serial/conversion.rs:3-38`, same bodies at `:12-21`,
    `:23-29`, `:31-37`. Diff is only the module doc and bound spelling
    (`Data = Vec<T>` vs projection).
- `DeviceFaer` and `DeviceCpuSerial` pairs:
  - working tree `rstsr-core/src/device_faer/conversion.rs:190-224`:
    `#[duplicate_item]` list at `:190-195` covers `Faer -> Serial`,
    `Serial -> Faer`, `Faer -> Faer`; impl at `:196`, `change_device` `:205`,
    `into_device` `:213`, `to_device` `:221`; all re-home storage and keep layout.
  - 0.10.4 `device_faer/conversion.rs:190-224`, same bodies. Diff is only the
    bound spelling.
- CPU BLAS devices:
  - `crates-device/rstsr-openblas/src/conversion.rs:3-39` macro,
    `:41-47` edge list: `(serial, BLAS)`, `(BLAS, serial)`, `(BLAS, BLAS)`,
    `(Faer, BLAS)`, `(BLAS, Faer)` (the Faer edges are `#[cfg(feature = "faer")]`).
  - 0.10.4 `rstsr-openblas-0.10.4/src/conversion.rs:3-39`, `:41-47` identical.
  - Same edge list at lines 41-47 in `rstsr-mkl`, `rstsr-blis`, `rstsr-aocl`,
    `rstsr-kml`, `rstsr-accelerate` (`crates-device/<crate>/src/conversion.rs`).
    No cross-CPU-BLAS-backend `DeviceChangeAPI` impl exists.

Ownership/result-layout building blocks:
- `into_owned`: working tree `rstsr-core/src/tensor/ownership_conversion.rs:285-292`
  (moves full-buffer layout via `into_owned_keep_layout`, otherwise
  `asarray((&self, TensorIterOrder::K))` at `:290`).
  0.10.4 `ownership_conversion.rs:264-271` (gather at `:269`), identical logic.
- `into_owned_keep_layout`: working tree `:178-189`; 0.10.4 `:167-178`.

### 1.2 `same_device`, `default_order`, `set_default_order`

Working tree:
- `rstsr-core/src/device_cpu_serial/device.rs:11-14`: `same_device` compares only
  `default_order`; `:16-22` accessors.
- `rstsr-core/src/device_faer/device.rs:48-53`: `same_device` compares
  `get_num_threads()` and `default_order()`; `:55-61` accessors.
- `rstsr-core/src/feature_rayon/device.rs:85-89`: base rayon device, same
  predicate (default order); `:90-96` accessors.
- `crates-device/rstsr-openblas/src/device.rs:40-44`: thread count and default
  order; `:46-52` accessors.
- `rstsr-core/src/tensor/device_conversion.rs:38-40` documents that default order
  is part of device identity.
- `rstsr-core/src/storage/device.rs:5-9` defines `DeviceBaseAPI` with these three
  methods.

0.10.4:
- `device_cpu_serial/device.rs:10-21` (`same_device` `:11`), `device_faer/device.rs:47-59`
  (`same_device` `:47`), `feature_rayon/device.rs:85-95` (`same_device` `:85`),
  `rstsr-openblas-0.10.4/src/device.rs:40-52`. Predicates are identical to the
  working tree.

### 1.3 `to_contig`, `into_contig`, `to_layout`, `FlagOrder`

Working tree:
- `rstsr-core/src/tensor/manipulation/to_contig.rs:11-51` `change_contig_f`
  (contiguity decided by `layout().c_contig()` / `f_contig()`; view when already
  contiguous; otherwise copy via `change_layout_f`); `:168` `to_contig`,
  `:180` `to_contig_f`, `:192` `into_contig_f`, `:222` `into_contig`;
  associated methods `:247` `to_contig`, `:280` `into_contig`.
- `rstsr-core/src/tensor/manipulation/to_layout.rs:10-46` `change_layout_f`
  (same layout: view; different layout: copy); `:184` `to_layout`,
  `:197` `to_layout_f`, `:232` `into_layout`; associated methods from `:271`.
- `to_contig` / `into_contig` take a runtime `FlagOrder`; `to_layout` takes a
  `Layout<D2>` value. A `FlagOrder` is not accepted by `to_layout`.
- `FlagOrder`: `rstsr-common/src/flags.rs:42-64` (enum at `:42`, aliases at
  `:52-55`, `Default` at `:58-64`). `RowMajor`/`ColMajor` are the `C`/`F` variants
  re-exported at `rstsr-common/src/flags.rs:304-305`.
0.10.4:
- `to_contig.rs`: `:8-46` `change_contig_f`, `:151` `to_contig`, `:163`
  `to_contig_f`, `:175` `into_contig_f`, `:205` `into_contig`, methods `:230`,
  `:263`, `:284`. Implementation bodies are identical to the working tree.
- `to_layout.rs`: `:8-44` `change_layout_f`, `:142` `to_layout`, `:155`
  `to_layout_f`, `:190` `into_layout`, methods from `:229`. Implementation
  bodies are identical.
- `rstsr-common-0.10.4/src/flags.rs:42` enum `FlagOrder`.

### 1.4 `to_vec`, `into_vec`, `to_raw`, `into_raw`

Working tree (`rstsr-core/src/tensor/ownership_conversion.rs`):
- `:474` `to_raw_f` (borrowing; gathers a 1-D tensor into a fresh raw buffer);
  `:527` `to_raw` (infallible sibling);
- `:541` `into_raw_f`; `:566` `into_raw` (moves when `idx_min == 0`,
  `idx_max == storage.len()`, `idx_max == layout.size()`, and
  `layout.stride()[0] > 0`; otherwise gathers via `to_raw_f`);
- `:629` `to_vec` returns `Vec<T>` and calls `to_vec_f`;
  `:636` `to_vec_f` asserts 1-D and calls `self.view().into_vec_f()`;
- `:651` `into_vec_f` on owned `Tensor`; `:721` `into_vec` on owned `Tensor`;
- `:735` `TensorView::into_vec_f`; `:745` `TensorView::into_vec`;
- `to_vec` requires `DeviceToCpuAPI<T>` (`rstsr-core/src/storage/device.rs:81-88`);
  CPU serial/Faer impls at `device_cpu_serial/device.rs:71-86` and
  `device_faer/device.rs:110-...`; CUDA `crates-device/rstsr-cuda/src/cpu.rs:20`;
  pinned `crates-device/rstsr-cuda/src/pinned/device.rs:218`.
- 1-D-only assertion message is now "to_raw..." / "to_vec..."; placement is
  `to_raw_f:475`, `to_vec_f:637`, `into_raw_f:542`, `into_vec_f:652`.

0.10.4 (`reg/rstsr-core-0.10.4/src/tensor/ownership_conversion.rs`):
- `:447` `to_raw_f`; `:499` `to_vec` returns `<B as DeviceRawAPI<T>>::Raw` and is
  implemented as `self.to_raw_f().rstsr_unwrap()`;
- `:510` `into_raw_f`; `:523` `into_raw` (same move condition as HEAD);
- `:534` `into_vec_f`; `:586` `into_vec`;
- no `to_raw`, no `to_vec_f`, no `TensorView::into_vec` in 0.10.4.
- `DeviceToCpuAPI` exists in 0.10.4 (`storage/device.rs:72`; serial `:70`; Faer
  `:108`), but `to_vec` did not use it; `into_vec_f` does.

### 1.5 Cross-device / layout guards and error origins

- Binary arithmetic guard (this is the guard hit by `&a + &b`):
  - working tree `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs:1586`:
    `rstsr_assert!(a.device().same_device(b.device()), DeviceMismatch)?;`
    (also `:1676`, `:1728`, `:1826`; output checks `:2003-2004`).
  - 0.10.4 `op_binary_arithmetic.rs:304` (also `:394`, `:446`, `:544`; output
    checks `:718-719`).
- Other binary-op guard: working tree `op_binary_common.rs:184`; 0.10.4 `:162`.
- `broadcast_arrays` guard: working tree `tensor/manipulation/broadcast.rs:332`;
  0.10.4 `:359`.
- Assignment guard: working tree `op_binary_assign.rs:1422`; 0.10.4 `:175`.
- Broadcast failure (`InvalidLayout`): `rstsr-common/src/layout/broadcast.rs:70`
  in both trees:
  `rstsr_assert_eq!(d1, d2, InvalidLayout, "Broadcasting failed.")?;`
- `rstsr_assert!` message construction: `rstsr-common/src/error.rs:183-195`;
  `rstsr_unwrap` panic format `:105-126` (panic at `:118`); same 0.10.4.
  The panic payload is `RSTSR Error: DeviceMismatch("<file>:<line>: Error::DeviceMismatch : a.device().same_device(b.device())")`.
- CPU conversion graph: serial, Faer, and each enabled CPU BLAS device convert
  with serial, themselves, and Faer (Faer edges gated on `faer`). There is no
  direct cross-CPU-BLAS edge. For backends that only implement serial and Faer
  host edges, a CPU BLAS tensor must make a CPU hop (for example
  `openblas -> serial -> faer`) before reaching that backend. Source:
  `crates-device/rstsr-cuda/src/conversion.rs:26,67,109,149,188`;
  `crates-device/rstsr-cuda/src/pinned/conversion.rs:27,72,115,151,195,234`;
  `crates-device/rstsr-hip/src/conversion.rs:26,67,109,149,188`. No CPU BLAS
  `DeviceChangeAPI` impls appear in those crates. This is the source reason for
  the CPU-route statement in `device_conv_06`; the anchor itself remains CPU-only
  and names no GPU backend.

### 1.6 Existing book claims checked against source

1. `book/docs/order-issue.mdx:46` says:
   "operations between row-major and column-major tensors are prohibited. This
   won't cause compile-time errors but will trigger runtime errors".
   This is overbroad and is contradicted by the source and by `order_interop_06`.
   - The binary-op guard checks `same_device` (device configuration identity,
     including default order), not tensor layout. There is no layout equality or
     compatibility check in that guard.
   - With one device value (`ColMajor`), `row` (explicit `.c()`, stride `[3,1]`)
     and `col` (explicit `.f()`, stride `[1,2]`) have the same stored device
     value, `same_device` is true, and `&row + &col` succeeds with values
     `[[0,3,6],[4,7,10]]` and an F layout (see `order_interop_06`).
   - The `DeviceMismatch` in `order_issue.rs` (`example_device_change_panics`)
     occurs because `a` and `b` were created under two device *values* with
     different default orders (row-major and column-major), so their stored
     devices differ in `same_device`; their layouts differ as a consequence.
     Source guard: `rstsr-core/src/tensor/operators/op_binary_arithmetic.rs`
     (HEAD `:1586`, 0.10.4 `:304`).
   - Layout can still cause a refusal, but through broadcasting rules and with a
     different error: for example `[2,3] * [3]` under a `ColMajor` device value
     fails with `InvalidLayout` from `rstsr-common/src/layout/broadcast.rs:70`
     (`order_interop_06_layout_panics`), not `DeviceMismatch`.
   - Suggested replacement wording: "Operations reject tensors whose device
     values are not the same device (`DeviceMismatch`); two tensors with
     different layouts can be combined when their device values agree, although
     broadcasting and result layout depend on the device default order."
2. `book/docs/order-issue.mdx:51` says CPU `change_device` works "without
   explicitly copying data, making this device switch computationally cost-free".
   The no-element-copy part is source-supported for CPU pairs (for example
   `device_cpu_serial/conversion.rs:13-22` re-homes `Vec<T>` into a new `Storage`
   with a cloned device value). "computationally cost-free" is informal: the
   tensor is consumed and the device value is cloned. Suggest "without copying
   tensor elements" rather than "cost-free" if the page is revised.
3. `book/docs/fundamentals/07-device_selection.mdx:107` says: "For the
   implemented host CPU device pairs ... the buffer is re-homed and the layout is
   kept, whatever the two device values are." This is true for `change_device`
   (and `to_device`, which returns a view) in the cases where the representation
   is preserved, and for `into_device` only when the input owns the storage and
   its layout covers the whole buffer (`ownership_conversion.rs:285-292`).
   `into_device` on a view copies even if the layout covers storage, and on a
   non-covering layout it gathers in K order and changes strides. The next
   sentence in the page acknowledges the non-covering gather; the first clause
   could be qualified to avoid implying that every form keeps the layout.
4. `book/docs/fundamentals/07-device_selection.mdx:82` and
   `order-issue.mdx:41`: "The default order is a property of the device value,
   not of the tensor." Source-supported. Nuance verified by
   `order_interop_01`: each tensor's storage holds a clone of the device value
   captured when the tensor was created; mutating an outer device variable later
   does not change existing tensors or the device snapshot stored in them, and
   the mutated device value is no longer `same_device` with them.
5. `book/docs/fundamentals/02-structure_and_ownership.mdx:112-117`:
   - `to_vec`/`into_vec` as host `Vec<T>` gather and `to_raw`/`into_raw` as the
     raw-buffer route match the working tree (`0.11.0-alpha.1`):
     `to_vec`/`to_vec_f` at
     `ownership_conversion.rs:629/636`, `to_raw`/`to_raw_f` at `:527/:474`.
   - They do NOT match the executable 0.10.4 listing version: in 0.10.4, `to_vec`
     returns the raw type via `to_raw_f` (`ownership_conversion.rs:499`), and
     `to_raw` does not exist. The listing `device_conv_05` therefore uses
     `to_vec`, `into_vec`, `to_raw_f`, and `into_raw`, all of which exist in both
     versions and behave identically on CPU (`Raw = Vec<T>`).
   - The CUDA/HIP host-copy claim in `02` is source-supported in the working tree
     (`crates-device/rstsr-cuda/src/cpu.rs:20`, pinned `:218`), but was not
     executed here (CPU-only host/listing scope).
   - "Both functions only accept 1-D tensors (they panic otherwise); flatten
     with `into_shape(-1)`": source-supported; guarded at
     `ownership_conversion.rs:475/637/542/652` in HEAD and through `to_raw_f` /
     `into_vec_f` in 0.10.4. Demonstrated in `device_conv_05`.
6. `book/docs/fundamentals/07-device_selection.mdx:100`: binary operators,
   assignment, and matmul report `DeviceMismatch` when device values are not the
   same device. Source-supported by the guard lines in 1.5.

## 2. Final anchor list and exact printed output

All outputs below are the exact stdout produced by the compiled test binary
(`--nocapture --test-threads=1`). The listing comments reproduce these lines
after `// output:`. Panic anchors have no `println!`; their comment blocks record
the panic expression (absolute cargo-registry paths are intentionally omitted from
listing comments; the source file is cited relative to the repository).

### Task A: appended to `structure_and_ownership.rs`

| Anchor | Test fn | Kind | Output summary |
| --- | --- | --- | --- |
| `device_conv_01` | `example_device_conv_01` | required | layout + values after conversions |
| `device_conv_02` | `example_device_conv_02` | required | two pointer booleans + two layouts |
| `device_conv_03` | `example_device_conv_03` | required | five booleans + gathered layout |
| `device_conv_04` | `example_device_conv_04` | required | three layouts + gathered values |
| `device_conv_05` | `example_device_conv_05` | required | Vec/raw values, pointer booleans, layout |
| `device_conv_06` | `example_device_conv_06` | required | two layouts + values |

#### `device_conv_01`
`to_device` / `into_device` / `change_device` and their `_f` forms on a
`Tensor<f64, DeviceFaer>` produced by `rt::arange((6.0, &device))`, converted to
`DeviceCpuSerial`. All six forms keep the pointer, stride `[3,1]`, shape `[2,3]`,
and values. (The conversion methods take `&device` directly; creation takes the
device in the argument tuple.)

```
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 1 2]
 [ 3 4 5]]
```

#### `device_conv_02`
Target/form/layout-dependent ownership and copying: owned full-buffer
`change_device` keeps the pointer; `to_device` returns a view with the same
pointer; `into_device` on a sliced view gathers into a new pointer and C layout;
`change_device` on a sliced view keeps pointer and layout `c`.

```
true
false
2-Dim (dyn), contiguous: c
shape: [3, 2], stride: [4, 1], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [3, 2], stride: [2, 1], offset: 0
```

#### `device_conv_03`
`same_device` is configuration identity (Faer: thread count and default order;
serial: default order), not a copy predicate. `rehomed` has `same_device` false
vs. source device and no copy; `gathered` has `same_device` true and copies.

```
false
true
false
true
false
2-Dim (dyn), contiguous: Cc
shape: [3, 2], stride: [2, 1], offset: 0
```

#### `device_conv_04`
Shape, dtype (`f64` via type annotations), values and targeted layout behavior:
`to_device` view keeps `c` layout `[4,1]`; `change_device` on an owned tensor
keeps `c` layout; `into_device` on a slice gathers to `Cc` `[2,1]` even though
the target device default order is `ColMajor`.

```
2-Dim (dyn), contiguous: c
shape: [3, 2], stride: [4, 1], offset: 0
2-Dim (dyn), contiguous: c
shape: [3, 2], stride: [4, 1], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [3, 2], stride: [2, 1], offset: 0
[[ 0 1]
 [ 4 5]
 [ 8 9]]
```

#### `device_conv_05`
Host `Vec` gather (`to_vec` copy, `into_vec` move), raw-buffer route (`to_raw_f`
copy, `into_raw` move; raw buffer is `Vec<f64>` on this CPU device), strided
`into_raw` gather, tensor-to-tensor any-rank transfer, and `into_shape(-1)`
flatten before `to_vec`.

```
[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
true
true
[0.0, 2.0, 4.0]
false
[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
```

#### `device_conv_06`
CPU-only edge graph: `DeviceCpuSerial` -> `DeviceFaer` -> `DeviceOpenBLAS` ->
`DeviceCpuSerial` all re-home the same buffer; a two-hop CPU route
`OpenBLAS -> serial -> Faer` works. No GPU runtime or device behavior is
mentioned in the anchor.

```
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 1 2]
 [ 3 4 5]]
```

### Task B: new file `device_order_interop.rs`

| Anchor | Test fn | Kind | Output summary |
| --- | --- | --- | --- |
| `order_interop_01` | `example_order_interop_01` | required | layouts, order flag, col/row sums |
| `order_interop_02` | `example_order_interop_02` | required | preserved F layout/values, row-major result |
| `order_interop_03` | `example_order_interop_03` | required | caller order, preserved C layout, continued values |
| `order_interop_04` | `example_order_interop_04` | required | five layouts |
| `order_interop_05` | `example_order_interop_05` | required | three layouts + two value matrices |
| `order_interop_06` | `example_order_interop_06` | required | layouts of row/col/sum + sum values |
| `order_interop_06_panics` | `example_order_interop_06_panics` | support | `DeviceMismatch` panic |
| `order_interop_06_layout_panics` | `example_order_interop_06_layout_panics` | support | `InvalidLayout` panic |

File header comment: CPU-only listings for device-order interoperability at
algorithm boundaries.

#### `order_interop_01`
Column-major main program: after `device.set_default_order(RowMajor)`, existing
tensors and earlier results keep their `Ff` layout and stored `ColMajor` device
snapshot; later creations and results use `Cc`. Also asserts the same logical
entries differ between the two creation orders (existing `[0,1] = 2.0`,
created `[0,1] = 1.0`, `col_sum[0,1] = 4.0`, `row_sum[0,1] = 2.0`).

```
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
F
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 4 8]
 [ 2 6 10]]
[[ 0 2 4]
 [ 6 8 10]]
```

#### `order_interop_02`
Row-major algorithm boundary: `a.change_device(&device_row)` on an owned
column-major-created tensor returns an owned `Tensor<f64, DeviceFaer>` with
`same_device(&device_row)` true, same pointer, shape `[2,3]`, preserved `Ff`
stride `[1,2]`, and preserved logical values. The row-major computation then
produces a `Cc` `[3,1]` result.

```
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
[[ 0 2 4]
 [ 1 3 5]]
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 3 6]
 [ 4 7 10]]
```

#### `order_interop_03`
Returning to the column-major program: `device_col.default_order()` is still
`ColMajor`; `out.change_device(&device_col)` returns an owned tensor with
`same_device` true, `ColMajor` order, preserved pointer and `Cc` `[3,1]` layout,
and the same returned values. A following column-major-created tensor and sum
use `Ff` `[1,2]`.

```
F
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 3 6]
 [ 4 7 10]]
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
[[ 0 5 10]
 [ 5 10 15]]
```

#### `order_interop_04`
Existing-tensor layout changes: `row` (C-contiguous from `base.to_layout([2,3].c())`)
has stride `[3,1]`; a runtime `FlagOrder` variable `order = ColMajor` drives
`to_contig(order)` (owned copy, stride `[1,2]`) and `into_contig(order)` (owned
copy, stride `[1,2]`); `to_contig(RowMajor)` on `row` returns a view (`is_ref`)
with stride `[3,1]` and the same pointer; `to_layout([2,3].f())` returns an owned
F layout. Values are preserved (`[0,1] = 2.0`, `[1,0] = 1.0`).

```
2-Dim, contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
2-Dim, contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
2-Dim, contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
2-Dim, contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
2-Dim, contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
```

#### `order_interop_05`
Crossing the boundary with `change_device` keeps pointer, raw buffer
`[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]`, stride `[1,2]`, and the column-major-created
logical values (`b[0,1] = 2.0`, `b[1,0] = 1.0`). Creating the same flat sequence
under row-major yields stride `[3,1]` and the other values (`fresh[0,1] = 1.0`,
`fresh[1,0] = 3.0`). Only `b.to_contig(RowMajor)` changes memory arrangement
(copy, stride `[3,1]`, logical values preserved).

```
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
[[ 0 2 4]
 [ 1 3 5]]
[[ 0 1 2]
 [ 3 4 5]]
```

#### `order_interop_06`
Two tensors created with the same `ColMajor` device value but explicit layouts
`.c()` and `.f()` have `same_device` true, strides `[3,1]` and `[1,2]`, and
different logical values at the same index. `&row + &col` is accepted and yields
stride `[1,2]` (device default order) and the expected sums. Comment cites
`rstsr-core/src/tensor/operators/op_binary_arithmetic.rs` as the guard location.

```
2-Dim (dyn), contiguous: Cc
shape: [2, 3], stride: [3, 1], offset: 0
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
2-Dim (dyn), contiguous: Ff
shape: [2, 3], stride: [1, 2], offset: 0
[[ 0 3 6]
 [ 4 7 10]]
```

#### `order_interop_06_panics` (support)
`#[should_panic(expected = "DeviceMismatch")]`. Two tensors on device values with
different default orders (row-major vs column-major) and layouts `.c()` vs `.f()`;
asserts `!same_device` before `&a + &b`. Actual panic (verified with
`--nocapture`; `<registry>` stands for the cargo registry absolute path):

```
RSTSR Error: DeviceMismatch("<registry>/rstsr-core-0.10.4/src/tensor/operators/op_binary_arithmetic.rs:304: Error::DeviceMismatch : a.device().same_device(b.device())")
```

Listing comment (no absolute path):

```
// panics:
// Error::DeviceMismatch : a.device().same_device(b.device())
```

#### `order_interop_06_layout_panics` (support)
`#[should_panic(expected = "InvalidLayout")]`. Same device value (`ColMajor`);
`a` has shape `[2,3]` layout `.c()`, `b` has shape `[3]`. `&a * &b` fails in
broadcasting, proving that layout/shape failures are a different error path from
the device guard. Actual panic:

```
RSTSR Error: InvalidLayout("<registry>/rstsr-common-0.10.4/src/layout/broadcast.rs:70: Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3")
```

Listing comment:

```
// panics:
// Error::InvalidLayout : Broadcasting failed. : d1 = 2 not equal to d2 = 3
```

## 3. HEAD-vs-0.10.4 differences

1. **`to_vec` return type and route (most important).**
   - 0.10.4: `to_vec(&self) -> <B as DeviceRawAPI<T>>::Raw`, implemented via
     `to_raw_f` (`ownership_conversion.rs:499`). No `to_vec_f`, no `to_raw`,
     no `TensorView::into_vec`.
   - Working tree: `to_vec(&self) -> Vec<T>` via `DeviceToCpuAPI`, plus `to_vec_f`,
     `to_raw`, and `TensorView::into_vec`.
   - Consequence: the "host Vec gather" versus "backend raw buffer" distinction is
     real in HEAD but collapses on CPU in 0.10.4 (and in HEAD on CPU) because both
     types are `Vec<T>`. On a device-memory backend, 0.10.4's `to_vec` returns the
     raw type while HEAD's `to_vec` gathers to a host `Vec<T>`. `device_conv_05`
     avoids the version difference by using only `to_vec`, `into_vec`, `to_raw_f`,
     and `into_raw`, all available in both, and by using a CPU device where the
     raw type is `Vec<f64>`.
2. **Error message strings for the 1-D guard.** 0.10.4 `to_raw_f` says
   "to_vec currently only support 1-D tensor"; HEAD says "to_raw..." / "to_vec...".
   No listing triggers these panics.
3. **Line numbers of the device guard.** The predicate is unchanged, but HEAD's
   `op_binary_arithmetic.rs` has extensive doc text; the reference-reference
   `&a + &b` guard moved from line 304 (0.10.4) to line 1586 (HEAD). The guard in
   `op_binary_common.rs` is 162 (0.10.4) vs 184 (HEAD); `broadcast_arrays` is 359
   vs 332; `op_binary_assign` is 175 vs 1422. Listing comments cite the file
   only, so they remain valid for both.
4. **Conversion impl bounds.** `device_cpu_serial/conversion.rs`,
   `device_faer/conversion.rs`, and `rstsr-openblas/src/conversion.rs` changed
   `R: DataCloneAPI<Data = Vec<T>>` to `Data = <Dev as DeviceRawAPI<T>>::Raw`
   (projection form). Bodies and behavior are identical.
5. **Documentation-only changes.** `TensorDeviceChangeAPI` and
   `to_contig`/`to_layout`/`ownership_conversion` docstrings were substantially
   expanded in HEAD. The implementation bodies for `change_device`,
   `into_device`, `to_device`, `to_owned`/`into_owned`, `to_contig`/`into_contig`,
   `to_layout`, `same_device`, `default_order`, and `set_default_order` are
   behaviorally identical to 0.10.4 for the cases exercised.
6. **`DeviceToCpuAPI` trait.** It already existed in 0.10.4
   (`reg/rstsr-core-0.10.4/src/storage/device.rs:72`), but 0.10.4's `to_vec` did
   not use it. `into_vec`/`into_vec_f` still use it in both.
7. **CUDA/HIP/GPU docs.** HEAD adds explicit host-copy and device-address
   documentation (for example `storage/device.rs:60-71`, CUDA `DeviceToCpuAPI`).
   These were not executed; the listings are CPU-only, so this report makes no
   runtime claim about GPU behavior.
8. **Book listings vs docs metadata.** Listings compile against 0.10.4 while
   `.mdx` pages declare `rstsr_version: "0.11.0-alpha.1"`. Every behavior
   demonstrated in the listings was verified to hold in 0.10.4 and source-checked
   in the working tree; the only behavioral divergence found is the `to_vec` /
   `to_raw` split noted above (and the pre-existing `DeviceToCpuAPI` doc changes).

## 4. Uncertainties and caveats

1. **Brief wording "with a device value passed in the argument tuple".**
   `to_device`, `into_device`, `change_device`, and their `_f` forms take a
   single `&device` argument; they do not take a tuple. Creation functions such
   as `rt::arange((6.0, &device))` and `rt::asarray((data, shape, &device))` do
   take the device inside the argument tuple. `device_conv_01` uses the tuple
   for creating the source tensors and `&device` for the conversions, and says
   so in a comment. If the prose writer intended a tuple form for conversion,
   source shows there is none.
2. **`to_layout` does not take a `FlagOrder`.**
   The brief said "`to_contig` / `into_contig` / `to_layout` with a runtime
   `FlagOrder`". In source, `to_contig` and `into_contig` take `FlagOrder`;
   `to_layout` takes a `Layout<D2>`. `order_interop_04` passes a runtime
   `FlagOrder` (`order = ColMajor`) to `to_contig`/`into_contig` and a layout
   value (`[2, 3].f()`) to `to_layout`. The anchor comment notes the distinction.
   If the prose says `to_layout` accepts a `FlagOrder`, it should be corrected.
3. **`to_raw` is HEAD-only.** The listing cannot call `to_raw` because it must
   compile against 0.10.4. It calls `to_raw_f().unwrap()` for the borrowing raw
   buffer and `into_raw()` for the consuming form. The prose can introduce
   `to_raw` for `0.11.0-alpha.1`; the report flags this so the writer does not
   claim the listing itself uses `to_raw`.
4. **CPU-route phrasing in `device_conv_06`.** The exact "required" cases are
   backends that implement changes only with serial and Faer (CUDA, HIP, and
   CUDA pinned in the current tree), because CPU BLAS devices have no direct edge
   to them. The anchor keeps this CPU-only by stating that a CPU BLAS device has
   no direct edge to a backend that only converts with serial or Faer, and
   demonstrating the CPU hop `OpenBLAS -> serial -> Faer`. It does not state any
   GPU execution behavior. If the prose writer wants to name GPU backends as the
   concrete case, cite `crates-device/rstsr-cuda/src/conversion.rs` and
   `crates-device/rstsr-hip/src/conversion.rs`; the anchor intentionally avoids
   those names.
5. **`DeviceOpenBLAS`/Faer edge feature gating.** The CPU BLAS crate's Faer
   edges are `#[cfg(feature = "faer")]`. This book build enables `faer` and
   `openblas`, so the edge list in `device_conv_06` is accurate for `features-default`.
   If another build omits `faer` from the BLAS crate, only serial and self edges
   exist.
6. **Panic anchors and absolute paths.** The panic payload contains cargo-registry
   absolute paths when running against 0.10.4. Listing comments deliberately omit
   them to honor the listing convention; source file and error expression are
   given in comments. The report gives the exact payload with a `<registry>`
   placeholder.
7. **`order_interop_06_layout_panics` duplicates an existing theme.** The
   existing `order_issue.rs` `example_broadcast_elementwise_fail_01` demonstrates
   the same column-major broadcast failure (`[2,3] * [3] -> InvalidLayout`). Our
   support anchor is self-contained for the new page; the prose writer may prefer
   to reuse the existing `order-issue` anchor instead. Both pass.
8. **Possible overlap with `device_selection.rs`.** The existing
   `same_device_not_copy` anchor (and `07-device_selection.mdx:102-107`) already
   teaches that `same_device` is not a copy predicate. Task A's `device_conv_02`
   and `device_conv_03` cover similar ground in more detail (views vs. owned
   tensors, `change_device` vs. `into_device`, Faer thread-count predicate, and
   both directions of false/true identity vs. copy). The prose writer should pick
   one presentation or cross-reference rather than duplicating both.
9. **`order_interop_01` device snapshot.** The test asserts
   `existing.device().default_order() == ColMajor` after the outer device value is
   changed to `RowMajor`. This relies on tensors storing a cloned device value at
   creation. Source confirms `Storage::new(data, device.clone())` and similar in
   construction paths; the test passes. It is a useful nuance for the prose
   ("does not change existing tensors" includes their stored device snapshot).
10. **No GPU or performance claims.** The listings are CPU-only. No timing,
    speedup, or GPU runtime behavior is asserted. The pre-existing
    `order-issue.mdx:51` "computationally cost-free" wording is noted in section
    1.6 as an informal phrasing, not a measured result.
11. **Existing behavior audit scope.** I read `book/docs/order-issue.mdx` and
    `book/docs/fundamentals/02-structure_and_ownership.mdx` read-only (also
    skimmed `07-device_selection.mdx` because it covers the same anchors) and
    checked the claims relevant to conversion/order/guards. I did not re-audit
    unrelated reshape/broadcast numerical claims beyond the guard paths above.
12. **Other agents' work in the same checkout.** `git status` shows other
    features-default listing files modified or added by other workers
    (`arithmetics_and_broadcasting.rs`, `indexing.rs`,
    `tensor_rust_conversion.rs`, `cpu_threading.rs`, `efficient_workflows.rs`,
    `ownership_techniques.rs`). I did not touch them. My `structure_and_ownership.rs`
    diff is a pure append (`+389` lines) after the pre-existing tests.

## 5. Reproduction commands

Full test command used (from `/home/a/rstsr_pack/rstsr/book`):

```
RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
RUSTFLAGS="-l openblas -l gomp -l lapack" \
cargo test -p features-default --test structure_and_ownership \
  --test device_order_interop -- --test-threads=1
```

Observed test lines:
- `device_order_interop`: 8 passed; 0 failed.
- `structure_and_ownership`: 10 passed; 0 failed.

To see the exact anchor stdout, rerun with `--nocapture --test-threads=1` (the
`// output:` comments match the statements' stdout, excluding the test harness's
`test <name> ...` prefix and the two `#[should_panic]` stderr messages).

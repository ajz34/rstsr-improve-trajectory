# Design notes — general shape/stride reduction and vecdot

## What the current planners refuse

The K-order reduction plan (`crates-device/rstsr-cuda/src/kernels/reduce_plan.rs`)
already generalizes the *keep* (output) side with a by-value `KeepMap`
(arbitrary strides, stride-0 broadcast, negative strides, up to 32 axes). Its
only structural restriction is the contracted part: `block_run` requires the
contracted axes to form one arithmetic progression (`stride[k] == stride[k-1] *
shape[k-1]` after sorting by `|stride|`). Gapped contractions, mixed
stride-0/stride-1 broadcast blocks and other multi-run layouts are refused.

Arg reductions additionally require the contracted part to be in logical C
order (`contracted_is_logical`), which is what blocks unsorted caller axes,
transposed full reductions and multi-axis negative strides.

Vecdot uses the older `classify_reduce`, which requires:

- one constant-step contracted block *and the same live-axis order* in both
  operands;
- a shape-order row-major output part for both operands (broadcast output axes
  break it);
- the output buffer itself in row-major unit-step order;
- at least one of the two sides to be unit-stride in both operands (a
  coalescing policy refusal, e.g. `pi,ip->p`), and raises `lanes` to fill the
  grid even when that puts lanes on a strided contraction.

## Generalization

### Contracted part: constant-step run + outer map

Represent the contracted enumeration as

```
m = outer * run_len + inner
offset(m) = inner * step + contract_outer_offset(outer)
```

- Value reductions (`Free` order): pick the longest arithmetic-progression
  slice of the live contracted axes in `|stride|` order; the remaining axes go
  into a `KeepMap` (fastest first) for `outer`. This keeps the fused
  contiguous/discontiguous decomposition the CPU uses, but expresses it as one
  run plus an offset map on the GPU.
- Arg reductions (`Logical` order): the linear index `m` must be the caller
  C-order ravel index. Keep caller order and take the longest arithmetic
  progression *suffix* of the live axes; the prefix becomes the outer map
  (fastest-first = reverse caller order). `m` is then the logical index, so the
  `contracted_is_logical` gate disappears.
- Fast path (`outer` empty, `run_len == n_contract`) is byte-for-byte the
  existing kernel loop (`m * step`); the general path adds `/` and `%` by
  `run_len` (plus a uniform branch) only when the layout cannot be a single
  run.

### Vecdot: two operand maps + common run

- Output side: enumerate `j` in the output buffer's storage order (axes sorted
  by `|lc.stride|`), build one `KeepMap` per operand (`la`/`lb` strides aligned
  to `lc`), and write `c` at `lc.offset() + j` when the sorted strides are a
  dense unit progression (`c_linear`), else via a third `KeepMap` of output
  strides. This handles arbitrary output layouts and stride-0 broadcast output
  axes.
- Contracted side: choose a common axis permutation (exhaustive for <= 4 live
  axes, else caller/reverse/stride-sorted candidates) maximizing the suffix
  that forms an arithmetic progression in **both** operands. The common suffix
  is the inner run (possibly different steps `sa`/`sb`); the prefix becomes one
  outer `KeepMap` per operand. This admits `pi,ip->p`, mixed C/F contractions,
  and multi-axis contractions where one operand's memory order differs, without
  changing element pairing.
- Geometry: lanes follow coalescing (`con_step==1` in both -> lanes on the
  contracted run; output fastest axis unit-stride in both -> lanes = 1; else
  sector-waste comparison). Grid shortfall is handled by splitting the
  contraction across `blockIdx.y` (same `choose_split` as unary) plus a small
  combine kernel, not by putting lanes on a strided side. This is the main
  expected win over the old vecdot plan on `ip,ip->p`, `tpi` cases and small
  output counts.
- Empty contraction is still a layout-aware zero fill; empty output returns.

## Tests to enable / update

- `rstsr-core/tests/core_func/linalg/test_vecdot_layout.rs`
- `rstsr-core/tests/core_func/reduction/test_reduce_stride0.rs`
- `rstsr-core/tests/core_func/reduction/test_unraveled_arg_cpu.rs`
  (the `i128` cell is split to a CPU-only file; GPU dtypes exclude i128)
- Remove the three `TESTCFG` skips (`argmax/argmin` transposed NaN and gapped
  3-D keepdims sum).
- Update device tests that pinned old refusals: `entry_develop/test_kernels.rs`,
  `test_reduce_complex.rs`, `test_reduce_integer.rs`, and `reduce_plan`/`reduce`
  host unit tests.

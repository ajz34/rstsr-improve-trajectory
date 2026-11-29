---
name: rstsr-layout-no-negative-strides
description: rstsr layouts can never carry a negative stride - Layout::new validates strides non-negative (ValueOutOfRange for "min" < 0), so any device wrapper's negative-stride refusal is defense in depth for direct construction only; a "materialize negative strides" tier is dead code in an einsum/contraction executor on top of rstsr views (2026-11-29)
metadata:
  type: project
---

Found while building the CUDA einsum engine (2026-11-29): `rstsr_common::Layout::new` runs
`check_strides(true)` which rejects negative strides (`ValueOutOfRange: "min" = -8 not match to
pattern 0..`), so a `TensorView` can never arrive with a negative stride through the public API.
The cuTENSOR wrapper still refuses negative strides at descriptor creation — that is defense in
depth for direct object-layer construction, not a reachable path for tensor-level callers.

Consequence for executor design: a "materialize operands with negative strides" tier is dead code
on top of rstsr views. The `einsum` engine's `OperandPlan` dropped its `needs_copy` flag for this
reason (probe-2's "negative stride -> INVALID_VALUE" facts remain true at the raw-FFI level).

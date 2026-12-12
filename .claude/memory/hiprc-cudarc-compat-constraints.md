---
name: hiprc-cudarc-compat-constraints
description: Owner's constraints (2026-12-12) for hiprc's cudarc-compatible wrapper — native FFI frozen unless very important, safe wrappers may only grow, compat FFI auto-generated, compat safe = parity check preferring strictness
metadata:
  type: project
---

Stated by the hiprc owner on 2026-12-12 as the assumptions for the
`import_as_cuda` architecture grilling (record:
`rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/GRILL-*.md`):

- Existing hiprc code: the safe wrappers will "either not change a lot, or
  increase"; the FFI bindings are "generally not changed, unless very
  important situation".
- Compat wrapper: "usually `use ... as ...`, but we allow difference,
  especially at safe wrapper".
- Compat FFI tier "must be auto-generated"; compat safe tier "can be parity
  check, not necessarily strict but better to be strict".

Consequence for any proposal: do not put compat needs into the FFI bindings;
close safe-tier gaps by adding, not by changing; name every deviation
explicitly instead of hiding it behind adapters.

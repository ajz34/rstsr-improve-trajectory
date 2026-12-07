---
name: generated-allow-list-and-feature-modes
description: The generated ffi_content.rs carries the crate-level lint allow list; `improper_ctypes` is load-bearing for BLIS/FLAME (FLA_Lock_s), so compile the feature mode that reaches a suppression before deleting it
metadata:
  type: reference
---

rstsr-ffi's generated `ffi_content.rs` starts with one crate-level allow list
(`_ALLOW` in `util_dyload.py`): non-camel/snake/upper-case, dead_code,
unused_variables, unused_unsafe, improper_ctypes, plus the clippy allows for
missing_safety_doc, type_complexity, too_many_arguments, manual_div_ceil,
ptr_offset_with_cast. Changing it requires regenerating **every** crate (all 29
modules embed it) and rerunning each `--check`.

`improper_ctypes` must stay: `rstsr-blis-ffi`'s `flame` module binds
`FLA_Lock_s`, which is not FFI-safe. A review called the crate-level
`#![allow(improper_ctypes)]` in `blis/src/lib.rs` dead because the default
feature set never fires it — but the `flame` feature does, and the old CI
compiled it via `--all-features` under clippy (the pair guards are
`cfg(all(not(clippy), ...))`). Lesson: check a lint suppression against the
feature mode that reaches it (`--all-features` clippy, `--all-targets`), not
the default build. The BLIS/AOCL `lib.rs` exceptions are gone; the emitted list
owns them.

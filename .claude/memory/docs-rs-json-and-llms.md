---
name: docs-rs-json-and-llms
description: docs.rs publishes platform-level llms.txt and per-crate rustdoc JSON; rstsr's JSON endpoint worked on 2026-12-16; JSON format_version is unstable and its shape depends on the crate's docs.rs feature set, so it cannot supply device-support facts beyond docstrings
metadata:
  type: reference
---

- `https://docs.rs/llms.txt` exists and tells agents to prefer rustdoc JSON
  over HTML. A per-crate docs URL such as `rstsr/0.10.4/llms.txt` returns 404;
  the guidance is site-level.
- `https://docs.rs/crate/rstsr/latest/json` returned HTTP 200 on 2026-12-16
  (a zstd-compressed variant also exists). The payload has a
  `format_version`; consumers must check it before parsing because rustdoc
  JSON is not a stable cross-Rust API.
- The JSON is generated from the crate's docs.rs feature set. The facade
  build does not enable the full device matrix (0.10.4 features:
  default/openblas/linalg/sci/tblis/dlpack; CUDA has its own docs.rs build), so
  the JSON cannot answer which devices the library implements. Device facts
  only travel there if the docstrings state them.
- docs.rs also carries a feature badge on the 0.10.4 linalg pages; that badge
  is a feature gate, not a device or verification statement.

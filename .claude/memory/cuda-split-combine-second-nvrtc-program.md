---
name: cuda-split-combine-second-nvrtc-program
description: rstsr-cuda reduction kernels - every template (entry, thread combine, warp combine) is a separate NVRTC program, so a macro used by @COMB@/@POST@ text must be substituted into each; small fixtures never reach the split gate and the suite stays green (min/max broke in 6bc956a, fixed 05de2bf)
metadata:
  type: project
---

In `crates-device/rstsr-cuda/src/kernels/reduce_*.rs` each kernel template is
rendered into its own NVRTC program. `@PREAMBLE@` (defines `RSTSR_MIN`/
`RSTSR_MAX`) was substituted only into the entry template, so `min`/`max` failed
at launch with `identifier "RSTSR_MAX" is undefined` on every reduction past the
split gate (`n_contract >= 1024`, `n_contract*n_out >= 2^20`, `groups < 512`;
a 2^20-element full reduction qualifies) while every test fixture stayed below
it. Found by the 2026-12-01 two-axis review of `261201/cuda-reduce-korder`.

- Rule: any macro that `@FOLD@`/`@COMB@`/`@POST@` text references must be defined
  first in **every** template that substitutes that token. Shared CUDA text
  belongs in one const spliced by token (`@KEEP_MAP@`, `@ARG_ACC@`).
- Guards now in place: host `combine_templates_carry_the_preamble`, the
  per-template token allow-lists, `rendered_source_is_complete` (entry + both
  combines, no `@` left), GPU `min_max_split_path_vs_cpu` (2^20 elements, warp
  and thread combine).
- Review lesson: verify every review point against HEAD and, for runtime
  claims, on the GPU before editing. Two items were wrong or unnecessary:
  `n_contract` in the combine kernels is live through `POST` (mean/var/std
  divide by it), and `ReducePlan::grid_blocks` had no production caller on
  `main` (`reduce.rs` already inlined it).

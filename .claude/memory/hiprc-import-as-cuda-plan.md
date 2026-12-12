---
name: hiprc-import-as-cuda-plan
description: State of hiprc's cudarc-compat layer (`import-as-cuda`) — design agreed 2026-12-12, plan and decision-record drafts written, nothing implemented; where they are and what is open
metadata:
  type: project
---

Design agreed over three grill rounds on 2026-12-12. The owner's closing
instruction: "Write plan and not immediately implement" — do not start the
implementation unless told; the owner hands work to agents (the `double2` fix
went to another agent).

- Plan and drafts: `rstsr-improve-trajectory/2026-12-11-hiprc-import-as-cuda/plan/`
  (decision record in hiprc's record format, wiring snippets, README section,
  crate/module docs, implementation plan with acceptance checklist); closing
  answers in `GRILL-OUTCOME.md`.
- Baseline: hiprc `main` @ `6563bde` (0.1.1 + PR #3 `double2`/aarch64 fix +
  PR #4 standalone generator workspace; generator runs via
  `cargo run --manifest-path bindings_generator/Cargo.toml -- …`). Open
  prerequisite: libloading is still 0.8 in hiprc.
- Defaults in the plan that go beyond the agreed text and await the owner's
  word: adapters in any tier with report status `adapted`; constants mapped by
  name with differing values reported; report baseline = all cudarc `cuda-*`
  features of the pin evaluated together.
- The study's scratch worktrees were removed; `proto/setup.sh` recreates them.

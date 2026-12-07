---
name: driver-translation-parity
description: the installed mechanical-translation rule for device BLAS/LAPACK twins (rstsr-agents skills/driver-translation-parity) and its owner rulings, 2026-12-07 — mechanical text, point-to-point functionality; seam takes tensors (shape A), the raw-pointer and Raw-generic shapes rejected; exceptions as named commits; CUDA-first
metadata:
  type: project
---

Rule: `rstsr-agents/skills/driver-translation-parity/SKILL.md` (installed
2026-12-07; committed in `rstsr-agents` as `dd9d2ad` on branch
`261207/cuda-linalg-tier`, not pushed; drafted in
`rstsr-improve-trajectory/2026-12-06-cuda-eigh/skill-draft/`). Sibling:
skill `cuda-linalg-translation` + ADR-0013 (the same landing). The CPU recipe
is skill `lapacke-translation`.

Owner rulings (2026-12-07, the draft's §10):

- **OP-2** — mechanical twin first and it must work; improvements and
  device-only additions land as *separate, explicitly named exception
  commits* (the `potrf`/`trsm` builder flip — `trsm` already twins the CPU
  flip, no exception needed; the batched/Jacobi drivers the GPU has and the
  CPU does not are additions, not translation rows).
- **OP-3** — the row-major bridge cost (`n²` scratch, two launches) is paid;
  avoiding it is a named exception.
- **OP-4** — shared test bodies preferred; a problem goes to the maintainer,
  not a silent per-device fork.
- **OP-5** — CUDA-first; a HIP backend gets a *new translation file pair*,
  never a symlinked/twinned CUDA file.
- **OP-1 — shape A**: the device seam takes tensor operands
  (`a: &mut TensorMutable<'_, T, DeviceCuda, Ix2>`, `lda` derived/checked
  inside; 1-D outputs like `w` stay raw pointers), as the committed
  `driver_syevd`/`driver_sygvd` free functions already do. **B rejected**
  (`*mut T, lda` moves the ordering guard to call sites — the wave-1
  trap-1 class); **C rejected** (a `Raw`-generic CPU seam would force one
  signature across libraries whose eigensolvers genuinely differ: cuSOLVER
  `syevd`/`heevd`, complex variants' real workspaces, the `X` API vs
  LAPACK's `dsyevd`/`zheevd`). Principle: "mechanical translation does not
  mean everything to be mechanical, but should be functionality
  point-to-point".

Tree state: `rstsr-cuda` is **not yet R1/R2-conformant** (builders hold
their seams inline — no `driver_impl/` tree, no seam traits; only
`driver_syevd`/`driver_sygvd` exist as `pub(crate)` free functions). The
rule governs new translations and the retrofit of the committed routines;
the retrofit's gate is the §9 path-parity test in `rstsr-cuda/tests/`,
which is not written yet. Why the device crate owns its tree: the CPU
`BlasDriverBaseAPI` pins `Raw = Vec<T>` (rstsr-blas-traits/src/trait_def.rs),
so `DeviceCuda` cannot implement it — duplication is the accepted price.
